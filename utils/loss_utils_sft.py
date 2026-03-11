import torch
import torch.nn.functional as F
import math
from transformers import TrainerCallback
from clearml import Task  # <<< add this import

THINK_START = "<think>"
THINK_END = "</think>"
ANSWER_START = "<answer>"
ANSWER_END = "</answer>"

class WeightedCotLoss:
    def __init__(self, tokenizer,
                 think_weight=0.5, answer_weight=2.0, other_weight=0.1,
                 ignore_index=-100, label_smoothing=0.0, special_tokens=True, mode='both'):
        self.special_tokens = special_tokens
        self.eos_id = tokenizer.eos_token_id
        prefix_sufix = ["","\n"]    # possible suffixes for think/ans tags to look for

        if special_tokens:
            ids = tokenizer.convert_tokens_to_ids
            self.tk_think0, self.tk_think1 = ids(THINK_START),  ids(THINK_END)
            self.tk_ans0,   self.tk_ans1   = ids(ANSWER_START), ids(ANSWER_END)
        # no special tokens are used - we build the tags variants to search for in labels
        else:  
            think_tag = "think"
            answer_tag = "answer"

            self.think_start = {}
            self.think_end = {}
            self.answer_start = {}
            self.answer_end = {}

            t_start = f"<{think_tag}>"
            t_end   = f"</{think_tag}>"
            a_start = f"<{answer_tag}>"
            a_end   = f"</{answer_tag}>"

            for s in prefix_sufix:
                for p in prefix_sufix:
                    self.think_start[p + t_start + s] = tokenizer.encode(p + t_start + s, add_special_tokens=False)
                    self.think_end[p + t_end + s]     = tokenizer.encode(p + t_end + s, add_special_tokens=False)
                    self.answer_start[p + a_start + s]= tokenizer.encode(p + a_start + s, add_special_tokens=False)
                    self.answer_end[p + a_end + s]    = tokenizer.encode(p + a_end + s, add_special_tokens=False)

                    # Add another entry with prefix " " (spacebar) and remove the spacebar token - this is needed because some model add "" (empty) token
                    # This is a hack becuase llava add an unnecery '' (empty) token when encoding the \n<answer>
                    self.think_start[" " + p + t_start + s] = tokenizer.encode(" " + p + t_start + s, add_special_tokens=False)
                    self.think_start[" " + p + t_start + s] = [x for x in self.think_start[" " + p + t_start + s] if x != tokenizer.encode(" ", add_special_tokens=False)[0]]

                    self.think_end[" " + p + t_end + s]     = tokenizer.encode(" " + p + t_end + s, add_special_tokens=False)
                    self.think_end[" " + p + t_end + s] = [x for x in self.think_end[" " + p + t_end + s] if x != tokenizer.encode(" ", add_special_tokens=False)[0]]

                    self.answer_start[" " + p + a_start + s]= tokenizer.encode(" " + p + a_start + s, add_special_tokens=False)
                    self.answer_start[" " + p + a_start + s] = [x for x in self.answer_start[" " + p + a_start + s] if x != tokenizer.encode(" ", add_special_tokens=False)[0]]

                    self.answer_end[" " + p + a_end + s]    = tokenizer.encode(" " + p + a_end + s, add_special_tokens=False)
                    self.answer_end[" " + p + a_end + s] = [x for x in self.answer_end[" " + p + a_end + s] if x != tokenizer.encode(" ", add_special_tokens=False)[0]]

        self.tw, self.aw, self.ow = float(think_weight), float(answer_weight), float(other_weight)
        self.ignore, self.eps = ignore_index, label_smoothing
        self.max_think_tokens=None            # disabled unless cap callback sets it
        self.mode = mode

        self.last_think_loss = None
        self.last_answer_loss = None
        self.last_other_loss = None

    def set_weights(self, w_think=None, w_answer=None, w_other=None):
        if w_think  is not None: self.tw = float(w_think)
        if w_answer is not None: self.aw = float(w_answer)
        if w_other  is not None: self.ow = float(w_other)

    def __call__(self, model_out, labels, num_items_in_batch):
        logits = model_out["logits"] if isinstance(model_out, dict) else model_out[0]
        logits = logits[..., :-1, :].contiguous()
        labels = labels[..., 1:].contiguous()     # shift

        B, T, V = logits.shape
        flat_logits = logits.view(-1, V)
        flat_labels = labels.view(-1)

        # raw CE per token (no reduction)
        ce = F.cross_entropy(flat_logits, flat_labels,
                             reduction="none", ignore_index=self.ignore)
        ce = ce.view(B, T)

        # build span masks
        think_m, end_think = self._span_mask(labels, self.think_start, self.think_end)
        ans_m, _   = self._span_mask(labels, self.answer_start, self.answer_end)
        
        # make sure only answer part has closing think tags
        think_m = think_m.bool() & ~end_think
        ans_m   = ans_m.bool() | end_think           

        active = labels != self.ignore          # (B, T) mask, same shape as ce & weights

        # make the final token bool for each segment
        think_tokens_full  = (think_m & active)
        answer_tokens_full = (ans_m   & active)
        other_tokens_full  = active & ~(think_tokens_full | answer_tokens_full)

        # label smoothing (optional)
        if self.eps > 0:
            log_probs = -F.log_softmax(flat_logits, dim=-1).view(B, T, V)
            smooth = log_probs.sum(dim=-1)                         # (B, T)
            ce = (1 - self.eps) * ce + self.eps / V * smooth

        # Extract_samples using end of text
        eot_hits = (labels == self.eos_id) & active
        eot_cum   = eot_hits.cumsum(dim=1)                     # (B, T)
        ex_ids_row = F.pad(eot_cum[:, :-1], (1, 0))            # shift so EOT belongs to the preceding sample
        ex_ids_row = ex_ids_row.masked_fill(~active, -1)       # -1 marks "no token"
        # Make IDs unique across rows (works for B>1 too)
        offsets = torch.cat(
            [torch.zeros(1, dtype=torch.long, device=labels.device),
            eot_hits.sum(dim=1).cumsum(dim=0)[:-1]]
        )
        ex_ids = (ex_ids_row + offsets.view(B, 1)).long()    # [is -1 between samples and counts i to batch size of samples]

        def group_mean(ce, ex_ids, mask):
            vals = ce.view(-1)
            ids  = ex_ids.view(-1)
            msk  = mask.view(-1) & (ids >= 0)
            if not msk.any():
                return ce.new_zeros(()) 
            
            ids  = ids[msk].long()                             
            vals = vals[msk].float()
            n_ex = int(ids.max().item()) + 1

            num = torch.zeros(n_ex, device=vals.device, dtype=torch.float32).index_add_(0, ids, vals)                 
            cnt = torch.zeros(n_ex, device=vals.device, dtype=torch.float32).index_add_(0, ids, torch.ones_like(vals))

            has = cnt > 0                                      
            per_ex_mean = num[has] / cnt[has].clamp_min(1.0)   
            return per_ex_mean.mean().to(ce.dtype).reshape(()) if has.any() else ce.new_zeros(())   

        mode = getattr(self, "mode", "both")  # "weights_only" 

        if mode == "weights_only":
            think_loss  = group_mean(ce, ex_ids, think_tokens_full)
            answer_loss = group_mean(ce, ex_ids, answer_tokens_full)
            other_loss  = group_mean(ce, ex_ids, other_tokens_full)

            # store for logging
            self.last_think_loss  = think_loss.detach()
            self.last_answer_loss = answer_loss.detach()
            self.last_other_loss  = other_loss.detach()

            loss = self.tw * think_loss + self.aw * answer_loss + self.ow * other_loss
            return loss


    @staticmethod
    def _span_mask(labels, start_ids, end_ids):
        """
        Vectorised mask: 1.0 inside each (start_id … end_id) span, 0.0 elsewhere.
        Handles multiple spans and missing ends.
        """
        device = labels.device
        B, T   = labels.shape

        def match_pattern(pattern_ids):
            pattern = torch.as_tensor(pattern_ids, device=device)
            k = pattern.numel()
            if k == 1:  # fast path
                return labels == pattern.item(), k

            window = labels.unfold(dimension=1, size=k, step=1)
            m = (window == pattern).all(dim=-1)  # (B, T-k+1)

            if k > 1:
                pad = torch.zeros(B, k-1, dtype=torch.bool, device=device)
                m = torch.cat([m, pad], dim=-1)
            return m, k

        # --- choose the first start pattern that matches ---
        if isinstance(start_ids, dict):
            start_hits = None
            for key, ids in start_ids.items():
                m, k_start = match_pattern(ids)
                if m.sum() > 0:
                    start_hits = m
                    break
            if start_hits is None:
                start_hits = torch.zeros_like(labels, dtype=torch.bool)
        else:
            start_hits, k_start = match_pattern(start_ids)

        # --- choose the first end pattern that matches ---
        if isinstance(end_ids, dict):
            ends_hit = None
            k_end = None
            for key, ids in end_ids.items():
                m, k = match_pattern(ids)
                if m.sum() > 0:
                    ends_hit = m
                    k_end = k
                    break
            if ends_hit is None:
                ends_hit = torch.zeros_like(labels, dtype=torch.bool)
                k_end = 1
        else:
            ends_hit, k_end = match_pattern(end_ids)

        # cumulative counts of start/end
        starts = start_hits.cumsum(dim=-1)
        ends   = ends_hit.cumsum(dim=-1)

        # build full mask for end pattern: cover k_end tokens starting at each end_hit
        end_full = torch.zeros_like(ends_hit)
        for shift in range(k_end):
            # shift to the right by `shift`
            end_full[:, shift:] |= ends_hit[:, :T-shift]

        mask = (starts > ends) | end_full
        return mask.float(), end_full



class InterpSchedule:
    """Interpolates section weights from start -> end across total_steps."""
    def __init__(self, total_steps, start=(1.0,1.0,1.0), end=(0.6,2.0,1.0), mode="cosine"):
        self.T = max(1, int(total_steps))
        self.start = tuple(float(x) for x in start)
        self.end   = tuple(float(x) for x in end)
        assert mode in ("linear", "cosine")
        self.mode = mode

    def weights(self, step):
        # base linear progress 0→1
        p = min(1.0, max(0.0, step / self.T))
        if self.mode == "cosine":
            p = 0.5 * (1 - math.cos(math.pi * p))  # smooth 0→1
        # interpolate elementwise
        tw = self.start[0] + p * (self.end[0] - self.start[0])
        aw = self.start[1] + p * (self.end[1] - self.start[1])
        ow = self.start[2] + p * (self.end[2] - self.start[2])
        return tw, aw, ow

class CurriculumWeightCallback(TrainerCallback):
    def __init__(self, loss_fn, scheduler_factory, scheduler_kwargs=None, min_w_think=0.30):
        self.loss_fn = loss_fn
        self.factory = scheduler_factory
        self.kw = scheduler_kwargs or {}
        self.min_w_think = float(min_w_think)
        self.scheduler = None

    def on_train_begin(self, args, state, control, **kwargs):
        # Inject total_steps if the schedule needs it and it wasn't provided
        if "total_steps" not in self.kw or self.kw["total_steps"] is None:
            total = args.max_steps if args.max_steps and args.max_steps > 0 else max(1, getattr(state, "max_steps", 1))
            self.kw["total_steps"] = total
        self.scheduler = self.factory(**self.kw)

    def on_step_begin(self, args, state, control, **kwargs):
        tw, aw, *rest = self.scheduler.weights(state.global_step)
        ow = rest[0] if rest else self.loss_fn.ow
        tw = max(self.min_w_think, tw) # protect from collapse if no think
        self.loss_fn.set_weights(w_think=tw, w_answer=aw, w_other=ow)



class CotLoggingCallback(TrainerCallback):
    """
    Injects weight + per-section loss metrics into ClearML directly.
    Also still adds them to `logs` for console printing.
    """
    def __init__(self, loss_fn):
        self.loss_fn = loss_fn
        self.logger = None

    def on_train_begin(self, args, state, control, **kwargs):
        # Attach to the current ClearML Task (if any)
        task = Task.current_task()
        if task is not None:
            self.logger = task.get_logger()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return

        # ---- 1) Update logs dict (for HF Printer / console etc.) ----
        logs["w_think"]  = float(self.loss_fn.tw)
        logs["w_answer"] = float(self.loss_fn.aw)
        logs["w_other"]  = float(self.loss_fn.ow)

        for key, attr in [
            ("loss_think",  "last_think_loss"),
            ("loss_answer", "last_answer_loss"),
            ("loss_other",  "last_other_loss"),
        ]:
            val = getattr(self.loss_fn, attr, None)
            if val is not None:
                logs[key] = float(val)

        # ---- 2) Explicitly log to ClearML ----
        # Only on main / world process zero to avoid duplicated curves
        if self.logger is None or not state.is_world_process_zero:
            return

        step = int(state.global_step)

        # weights group
        self.logger.report_scalar(title="weights", series="think",  iteration=step, value=float(self.loss_fn.tw))
        self.logger.report_scalar(title="weights", series="answer", iteration=step, value=float(self.loss_fn.aw))
        self.logger.report_scalar(title="weights", series="other",  iteration=step, value=float(self.loss_fn.ow))

        # per-section losses group
        if self.loss_fn.last_think_loss is not None:
            self.logger.report_scalar(
                title="loss_sections", series="think",
                iteration=step, value=float(self.loss_fn.last_think_loss)
            )
        if self.loss_fn.last_answer_loss is not None:
            self.logger.report_scalar(
                title="loss_sections", series="answer",
                iteration=step, value=float(self.loss_fn.last_answer_loss)
            )
        if self.loss_fn.last_other_loss is not None:
            self.logger.report_scalar(
                title="loss_sections", series="other",
                iteration=step, value=float(self.loss_fn.last_other_loss)
            )

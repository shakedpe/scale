import json
import math
import os
import re
from string import ascii_uppercase, ascii_lowercase
from collections import OrderedDict


def nanmean(results):
    valid = [x for x in results if x is not None and not math.isnan(x)]
    return sum(valid) / len(valid) if valid else 0.0

def options_to_str(options_prompt):
    option_prompt_str = ""
    for i, option in enumerate(options_prompt):
        option_choice = chr(ord("A") + i)
        option_prompt_str += f"{option_choice}. {option}\n"

    option_prompt_str = option_prompt_str.rstrip("\n")
    return option_prompt_str


def doc_to_visual(doc):
    image_list = []
    if "query_image" in doc:
        image_list.append(doc["query_image"].convert("RGB"))
    for i in range(5):
        id = f"choice_image_{i}"
        if id in doc and doc[id] is not None:
            image_list.append(doc[id].convert("RGB"))
    assert len(image_list) < 6, "Maximum 5 images allowed for ICON-QA"
    return image_list


def doc_to_text(doc, lmms_eval_specific_kwargs):
    question = doc["question"]
    ques_type = doc["ques_type"]
    options_prompt = []

    if ques_type == "choose_img":
        options_prompt.append("The first image.")
        options_prompt.append("The second image.")

        options_str = options_to_str(options_prompt)
        full_prompt = f"{lmms_eval_specific_kwargs['pre_prompt']}{lmms_eval_specific_kwargs['statement']}{lmms_eval_specific_kwargs['options_statement'].format(question=question, options=options_str)}{lmms_eval_specific_kwargs['post_prompt']}"

    elif ques_type == "choose_txt":
        choices = doc["choices"].split(",")
        for i, choice in enumerate(choices):
            options_prompt.append(f"{choice}")

        options_str = options_to_str(options_prompt)
        full_prompt = f"{lmms_eval_specific_kwargs['pre_prompt']}{lmms_eval_specific_kwargs['statement']}{lmms_eval_specific_kwargs['options_statement'].format(question=question, options=options_str)}{lmms_eval_specific_kwargs['post_prompt']}"

    elif ques_type == "fill_in_blank":
        full_prompt = f"{lmms_eval_specific_kwargs['pre_prompt']}{lmms_eval_specific_kwargs['statement']}{lmms_eval_specific_kwargs['freeform_statement'].format(question=question)}{lmms_eval_specific_kwargs['post_prompt']}"

    return full_prompt

def str_to_abc(options_prompt):
    if isinstance(options_prompt,str):
        items = [t.strip() for t in re.split(r"[,\|;/\n]+|\s{2,}", options_prompt) if t.strip()]
    else:
        items = options_prompt
    n = len(items)
    letters = (ascii_uppercase)[:n]
    return OrderedDict(zip(letters, items))

def test_process_results(doc, results):
    ques_type = doc["ques_type"]
    grade = doc["grade"]
    pred = results[0]
    questionId = doc["question_id"]
    answer = doc["answer"]
    if doc["choices"] is not None:
        abcd_dict = str_to_abc(doc["choices"])  # e.g., {'A':'4','B':'5','C':'6','D':'7'}

        orig_pred = pred  
        # extract a single leading letter (A–Z)
        m = re.match(r"\s*([A-Z])\b", orig_pred, flags=re.I)
        if not m:
            # no letter found; keep pred as-is and continue
            # (optional) print/log a note
            print(f"No choice letter in pred: {orig_pred!r}")
        else:
            try:
                letter = m.group(1).upper()
                pred = abcd_dict[letter]   # replace pred with mapped choice text
            except KeyError as e:
                # letter not in dict — keep pred as-is
                print(f"Error: {e}")
                pred = orig_pred
            

    # score_reasoning = iconqa_eval_result(pred, answer)
    # score_reasoning = 1.0 if score_reasoning else 0.0

    score = relaxed_correctness(pred, answer)
    score = 1.0 if score else 0.0

    return_dict = {"relaxed_overall": score}
    if ques_type in ["fill_in_blank", "choose_txt"]:
        return_dict["relaxed_valid"] = score
        if ques_type == "fill_in_blank":
            return_dict["relaxed_fill_in_blank"] = score
        elif ques_type == "choose_txt":
            return_dict["relaxed_choose_txt"] = score
        if grade == 'grade1':
            return_dict["relaxed_valid_grade1"] = score
        elif grade == 'kindergarten':
            return_dict["relaxed_valid_kindergarten"] = score
    else:
        return_dict["relaxed_valid"] = float('nan')  # excluded from nanmean aggregation
        return_dict["relaxed_choose_img"] = score
    return return_dict

    # return {"anls": {"questionId": int(questionId), "question_type":ques_type, "answer": answer, "pred_answer": pred},
    #         "reasoning_overall":score_reasoning}

def iconqa_eval_result(prediction, target):
    ans_in_pred = False
    if isinstance(target,list):
        if any(ans.lower() in prediction.lower() for ans in target):
            ans_in_pred = True
    else:
        if target.lower() in prediction.lower():
            ans_in_pred = True
        
    return ans_in_pred


def levenshtein_distance(s1, s2):
    if len(s1) > len(s2):
        s1, s2 = s2, s1

    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
        distances = distances_
    return distances[-1]

def iconqa_filter_result_mean(results):
    """https://github.com/QwenLM/Qwen-VL/blob/master/eval_mm/infographicsvqa_eval.py"""
    values = []
    thresh_hold = 0.5
    # # Unwrap predictions if it's a nested list
    # pred = predictions[0] if isinstance(predictions[0], str) else predictions[0][0]

    # for answer in references:
    #     # preprocess both the answers - gt and prediction
    #     gt_answer = " ".join(answer.strip().lower().split())
    #     det_answer = " ".join(pred.strip().lower().split())

    #     dist = levenshtein_distance(gt_answer, det_answer)
    #     length = max(len(answer.upper()), len(pred.upper()))
    #     values.append(0.0 if length == 0 else float(dist) / float(length))

    # question_result = 1 - min(values)

    # if question_result < thresh_hold:
    #     question_result = 0
    # return {"anls": question_result}

    total_count = 0
    total_correct = 0
    for result in results:
        if result["question_type"] != "choose_img":
            total_count += 1

            # preprocess both the answers - gt and prediction
            gt_answer = " ".join(result["answer"].strip().lower().split())
            det_answer = " ".join(result["pred_answer"].strip().lower().split())

            dist = levenshtein_distance(gt_answer, det_answer)
            length = max(len(result["answer"].upper()), len(result["pred_answer"].upper()))
            values.append(0.0 if length == 0 else float(dist) / float(length))

            # if result["answer"].lower() in result["pred_answer"].lower():
            #     total_correct += 1
        else:
            continue
        question_result = 1 - min(values)

    if question_result < thresh_hold:
        question_result = 0
        
    return {"anls": question_result}#total_correct / total_count if total_count != 0 else 0

def relaxed_correctness(prediction, target, max_relative_change: float = 0.05) -> bool:
    """Calculates relaxed correctness.

    The correctness tolerates certain error ratio defined by max_relative_change.
    See https://arxiv.org/pdf/2203.10244.pdf, end of section 5.1:
    “Following Methani et al. (2020), we use a relaxed accuracy measure for the
    numeric answers to allow a minor inaccuracy that may result from the automatic
    data extraction process. We consider an answer to be correct if it is within
    5% of the gold answer. For non-numeric answers, we still need an exact match
    to consider an answer to be correct.”

    This funcion is taken from https://github.com/QwenLM/Qwen-VL/blob/34b4c0ee7b07726371b960911f249fe61b362ca3/eval_mm/evaluate_vqa.py#L113
    Args:
      target: List of target string.
      prediction: List of predicted string.
      max_relative_change: Maximum relative change.

    Returns:
      Whether the prediction was correct given the specified tolerance.
    """

    def _to_float(text: str):
        try:
            if text.endswith("%"):
                # Convert percentages to floats.
                return float(text.rstrip("%")) / 100.0
            else:
                return float(text)
        except ValueError:
            return None

    prediction_float = _to_float(prediction)
    target_float = _to_float(target)
    if prediction_float is not None and target_float:
        relative_change = abs(prediction_float - target_float) / abs(target_float)
        return relative_change <= max_relative_change
    else:
        return prediction.lower() == target.lower()


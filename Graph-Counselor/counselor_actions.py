"""Compound action parser from the pinned Graph Counselor revision."""
import re

def split_checks(input_string):
    action_list = get_compound_func(input_string)
    if action_list:
        return action_list
    else:
        pattern = r'\w+\[.*?\]'
        # Use re.findall to get all matches
        result = re.findall(pattern, input_string)
        return result

def split_compound_func(input_string):
    pattern = r'(\w+)\[(\w+\[.*?\]), (.*?)\]'
    match = re.match(pattern, input_string)
    if match:
        outer_function_name = match.group(1)
        inner_function_call = match.group(2)
        inner_function_name = re.search(r'(\w+)\[', inner_function_call).group(1)
        inner_function_args = re.search(r'\[(.*?)\]', inner_function_call).group(1)
        arg_for_outer_function = match.group(3)

        mid = f"{inner_function_name}[{inner_function_args}]"
        new_outer_function_call = f"{outer_function_name}[mid, {arg_for_outer_function}]"

        return mid, new_outer_function_call
    return None, None

def get_compound_func(input_string):
    pattern = r'\w+\[\w+\[.*?\], .*?\]'
    match_list = re.findall(pattern, input_string)
    action_list = []
    if match_list:
        for match in match_list:
            mid, new_call = split_compound_func(match)
            action_list.append(mid)
            action_list.append(new_call)
        return action_list
    return None

def get_action_list(string):
    if string[:len('Finish')] == 'Finish':
        pattern = r'Finish\[.*?\]'
        matches = re.findall(pattern, string)
        if matches:
            string = matches[0]
        return [string]
    else:
        # return string.split(', ')
        return split_checks(string)

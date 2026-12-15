import json
import re
from string import Template
from typing import Optional, Union, List, TypedDict
from .config_utils import BaseConfig

class TextChatMessage(TypedDict):
    """Representation of a single text-based chat message in the chat history."""
    role: str
    content: Union[str, Template]

def convert_format_to_template(original_string: str, placeholder_mapping: Optional[dict]=None, static_values: Optional[dict]=None) -> str:
    """
    Converts a .format() style string to a Template-style string.

    Args:
        original_string (str): The original string using .format() placeholders.
        placeholder_mapping (dict, optional): Mapping from original placeholder names to new placeholder names.
        static_values (dict, optional): Mapping from original placeholders to static values to be replaced in the new template.

    Returns:
        str: The converted string in Template-style format.
    """
    placeholder_mapping = placeholder_mapping or {}
    static_values = static_values or {}
    placeholder_pattern = re.compile('\\{(\\w+)\\}')

    def replace_placeholder(match):
        original_placeholder = match.group(1)
        if original_placeholder in static_values:
            return str(static_values[original_placeholder])
        new_placeholder = placeholder_mapping.get(original_placeholder, original_placeholder)
        return f'${{{new_placeholder}}}'
    template_string = placeholder_pattern.sub(replace_placeholder, original_string)
    return template_string

def safe_unicode_decode(content: Union[bytes, str]) -> str:
    """
    Safely decodes a string or byte sequence containing Unicode escape sequences into a properly decoded Unicode string.

    Args:
        content (Union[bytes, str]): The input data, either as a byte sequence or a string, which may contain Unicode escape sequences.

    Returns:
        str: The decoded Unicode string with escape sequences replaced by their corresponding characters.
    
    Raises:
        AttributeError: If the input is neither bytes nor a string.
    """
    unicode_escape_pattern = re.compile('\\\\u([0-9a-fA-F]{4})')

    def replace_unicode_escape(match: re.Match) -> str:
        return chr(int(match.group(1), 16))
    if isinstance(content, bytes):
        content = content.decode('utf-8')
    elif not isinstance(content, str):
        raise AttributeError('Input must be of type bytes or str.')
    decoded_content = unicode_escape_pattern.sub(replace_unicode_escape, content)
    return decoded_content

def fix_broken_generated_json(json_str: str) -> str:
    """
    Fixes a malformed JSON string by:
    - Removing the last comma and any trailing content.
    - Iterating over the JSON string once to determine and fix unclosed braces or brackets.
    - Ensuring braces and brackets inside string literals are not considered.

    If the original json_str string can be successfully loaded by json.loads(), will directly return it without any modification.
    
    Args:
        json_str (str): The malformed JSON string to be fixed.

    Returns:
        str: The corrected JSON string.
    """

    def find_unclosed(json_str):
        """
        Identifies the unclosed braces and brackets in the JSON string.

        Args:
            json_str (str): The JSON string to analyze.

        Returns:
            list: A list of unclosed elements in the order they were opened.
        """
        unclosed = []
        inside_string = False
        escape_next = False
        for char in json_str:
            if inside_string:
                if escape_next:
                    escape_next = False
                elif char == '\\':
                    escape_next = True
                elif char == '"':
                    inside_string = False
            elif char == '"':
                inside_string = True
            elif char in '{[':
                unclosed.append(char)
            elif char in '}]':
                if unclosed and (char == '}' and unclosed[-1] == '{' or (char == ']' and unclosed[-1] == '[')):
                    unclosed.pop()
        return unclosed
    try:
        json.loads(json_str)
        return json_str
    except json.JSONDecodeError as e:
        pass
    last_comma_index = json_str.rfind(',')
    if last_comma_index != -1:
        json_str = json_str[:last_comma_index]
    unclosed_elements = find_unclosed(json_str)
    closing_map = {'{': '}', '[': ']'}
    for open_char in reversed(unclosed_elements):
        json_str += closing_map[open_char]
    return json_str

def filter_invalid_triples(triples: List[List[str]]) -> List[List[str]]:
    """
    Filters out invalid and duplicate triples from a list of triples.

    A valid triple meets the following criteria:
    1. It contains exactly three elements.
    2. It is unique within the list (no duplicates in the output).

    The function ensures:
    - Each valid triple is converted to a list of strings.
    - The order of unique, valid triples is preserved.
    - Do not apply any text preprocessing techniques or rules within this function.
    
    Args:
        triples (List[List[str]]): 
            A list of triples (each a list of strings or elements that can be converted to strings).

    Returns:
        List[List[str]]: 
            A list of unique, valid triples, each represented as a list of strings.
    """
    unique_triples = set()
    valid_triples = []
    for triple in triples:
        if len(triple) != 3:
            continue
        valid_triple = [str(item) for item in triple]
        if tuple(valid_triple) not in unique_triples:
            unique_triples.add(tuple(valid_triple))
            valid_triples.append(valid_triple)
    return valid_triples
PROMPT_JSON_TEMPLATE = {'ner': {'type': 'object', 'properties': {'named_entities': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 0}}, 'required': ['named_entities']}, 'triples': {'type': 'object', 'properties': {'triples': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 3, 'minItems': 3}, 'minItems': 0}}, 'required': ['triples']}, 'fact': {'type': 'object', 'properties': {'fact': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 3, 'minItems': 3}, 'minItems': 0}}, 'required': ['fact']}, 'json': {'type': 'object'}, 'qa_cot': {'type': 'object', 'required': ['Thought', 'Answer'], 'properties': {'Thought': {'type': 'string', 'minLength': 1, 'maxLength': 2000}, 'Answer': {'type': 'string', 'minLength': 1, 'maxLength': 200}}}}

def num_tokens_by_tiktoken(text: str):
    import tiktoken
    enc = tiktoken.encoding_for_model('gpt-3.5-turbo')
    return len(enc.encode(text))
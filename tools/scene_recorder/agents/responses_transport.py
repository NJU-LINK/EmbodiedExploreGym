"""Translate the agent's canonical history to stateless Responses API input.

Only visual user messages following tool execution move into tool output. The
canonical history and evaluator events stay unchanged. No image is discarded.
"""
from copy import deepcopy


def content_parts(content):
    if isinstance(content, str):
        return [{'type': 'input_text', 'text': content}]
    parts = []
    for part in content or []:
        kind = part.get('type')
        if kind == 'text':
            parts.append({'type': 'input_text', 'text': part['text']})
        elif kind == 'image_url':
            image = part['image_url']
            parts.append({'type': 'input_image', 'image_url': image['url'],
                          'detail': image.get('detail', 'auto')})
        else:
            raise ValueError(f'Unsupported Responses content part: {kind}')
    return parts


def build_input(messages):
    items, outputs, calls = [], {}, set()
    last_tool = None
    for message in messages:
        role = message['role']
        if role == 'assistant':
            native = message.get('_responses_output')
            if native is not None:
                items.extend(deepcopy(native))
                calls.update(i['call_id'] for i in native if i.get('type') == 'function_call')
            else:
                if message.get('content'):
                    items.append({'role': 'assistant', 'content': message['content']})
                for call in message.get('tool_calls', []):
                    call_id = call['id']
                    calls.add(call_id)
                    items.append({'type': 'function_call', 'call_id': call_id,
                                  'name': call['function']['name'], 'arguments': call['function']['arguments']})
            # A later visual message must not be moved backwards across a new
            # assistant turn unless a tool result has since been appended.
            last_tool = None
        elif role == 'tool':
            call_id = message['tool_call_id']
            if call_id not in calls or call_id in outputs:
                raise ValueError(f'Unpaired or duplicate tool output: {call_id}')
            output = {'type': 'function_call_output', 'call_id': call_id,
                      'output': content_parts(message.get('content', ''))}
            outputs[call_id] = output
            items.append(output)
            last_tool = call_id
        elif role in ('system', 'developer', 'user'):
            content = message.get('content', '')
            visual = isinstance(content, list) and any(p.get('type') == 'image_url' for p in content)
            target = message.get('_visual_tool_call_id', last_tool)
            if role == 'user' and visual and target is not None:
                if target not in outputs:
                    raise ValueError(f'Visual evidence has no matching tool output: {target}')
                outputs[target]['output'].extend(content_parts(content))
            else:
                items.append({'role': role, 'content': content_parts(content)})
        else:
            raise ValueError(f'Unsupported message role: {role}')
    missing = calls - outputs.keys()
    if missing:
        raise ValueError(f'Missing tool results: {sorted(missing)}')
    return items


def build_request(model, messages, tools, max_tokens, reasoning_effort=None):
    request = dict(model=model, input=build_input(messages), max_output_tokens=max_tokens,
                   store=False, include=['reasoning.encrypted_content'])
    if reasoning_effort:
        request['reasoning'] = {'effort': reasoning_effort}
    if tools:
        request['tools'] = [dict(type='function', **dict(schema['function'], strict=False)) for schema in tools]
        request['tool_choice'] = 'auto'
    return request


def normalize(response, retries):
    if isinstance(response, str) or not hasattr(response, 'output'):
        raise RuntimeError('Responses endpoint returned a non-Responses payload; check API base/content type')
    if response.status not in ('completed', 'incomplete'):
        raise RuntimeError(f'Responses request status={response.status}; no completed model output')
    # Never execute potentially truncated calls.
    if response.status == 'incomplete':
        raise RuntimeError(f'Responses output incomplete: {response.incomplete_details}')
    native = [item.model_dump(mode='json', exclude_none=True) for item in response.output]
    unsupported = [i.get('type') for i in native if i.get('type') not in ('message', 'reasoning', 'function_call')]
    if unsupported:
        raise RuntimeError(f'Unsupported Responses output items: {unsupported}')
    calls = [{'id': i['call_id'], 'type': 'function', 'function': {
        'name': i['name'], 'arguments': i['arguments']}} for i in native if i.get('type') == 'function_call']
    text = ''.join(p.get('text', '') for i in native if i.get('type') == 'message'
                   for p in i.get('content', []) if p.get('type') == 'output_text')
    usage = response.usage
    return dict(content=text, tool_calls=calls, finish_reason='tool_calls' if calls else 'stop',
                usage={'prompt_tokens': usage.input_tokens, 'completion_tokens': usage.output_tokens} if usage else {},
                timeout_retries=retries, api_mode='responses', _responses_output=native)


def assistant_message(response):
    message = dict(role='assistant', content=response['content'])
    if response.get('tool_calls'):
        message['tool_calls'] = response['tool_calls']
    if '_responses_output' in response:
        message['_responses_output'] = response['_responses_output']
    return message


def bind_visuals(messages, call_id, enabled):
    return [dict(m, _visual_tool_call_id=call_id) if enabled else m for m in messages]

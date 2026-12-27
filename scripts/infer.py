"""Run the pinned public Barbet checkpoint without altering its parameter dtypes."""
import argparse
import json
import os
from pathlib import Path
import sys
import shutil
import unicodedata


def ocr_messages(template, pairs):
    """Reuse the released, visible-reference EDIT task with new aligned text blocks."""
    if any(not text.strip() for pair in pairs for text in pair):
        raise ValueError('Both sides of an OCR pair must contain text.')
    if all(reference == candidate for reference, candidate in pairs):
        raise ValueError('The OCR edit example expects a known discrepancy. All pairs are identical.')
    messages = template['messages']
    prefix = 'BARBET_SFT_REQUEST_V3(payload='
    surface = messages[-1]['content']
    if not surface.startswith(prefix) or not surface.endswith(')'):
        raise ValueError('Unexpected OCR example format.')
    payload = json.loads(surface[len(prefix):-1])
    for block in payload['inputs']:
        column = {'reference_ocr': 0, 'ocr_hypothesis': 1}[block['type']]
        block['units'] = [
            {'id': f"{block['id']}:u{i:02d}", 'text': pair[column]}
            for i, pair in enumerate(pairs, 1)
        ]
    messages[-1]['content'] = prefix + json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + ')'
    return messages


def ocr_blocks(messages):
    """Return aligned OCR edit blocks, or None for a different task."""
    raw = messages[-1]['content']
    prefix = 'BARBET_SFT_REQUEST_V3(payload='
    if not raw.startswith(prefix):
        return None
    if not raw.endswith(')'):
        raise ValueError('Missing closing parenthesis on the structured request.')
    try:
        request = json.loads(raw[len(prefix):-1])
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid request JSON at line {exc.lineno}, column {exc.colno}.') from exc
    if not isinstance(request, dict):
        raise ValueError('Expected an object in the structured request.')
    if request.get('task_family') != 'OCR_CORRECTION' or request.get('primitive') != 'EDIT':
        return None
    blocks = {}
    seen = set()
    inputs = request.get('inputs')
    if not isinstance(inputs, list):
        raise ValueError('OCR inputs must be a list of aligned blocks.')
    for block in inputs:
        if not isinstance(block, dict) or block.get('type') not in ('reference_ocr', 'ocr_hypothesis'):
            raise ValueError('Expected reference_ocr and ocr_hypothesis blocks.')
        kind = block['type']
        units = block.get('units')
        if kind in blocks or not isinstance(units, list) or not units:
            raise ValueError(f'Expected one nonempty {kind} block.')
        for index, unit in enumerate(units, 1):
            label = f'{kind} unit {index}'
            if not isinstance(unit, dict) or not isinstance(unit.get('id'), str) or not unit['id'].strip():
                raise ValueError(f'{label} needs an evidence ID.')
            if unit['id'] in seen:
                raise ValueError(f'Duplicate evidence ID at {label}. Give each unit a unique ID.')
            seen.add(unit['id'])
            if not isinstance(unit.get('text'), str) or not unit['text'].strip():
                raise ValueError(f'{label} needs nonempty text.')
        blocks[kind] = units
    if len(blocks) != 2 or len(blocks['reference_ocr']) != len(blocks['ocr_hypothesis']):
        raise ValueError('Expected the same number of aligned reference and OCR units.')
    return blocks['reference_ocr'], blocks['ocr_hypothesis']


def inspect_ocr(ref, hyp):
    """Wrap the human-readable view without changing the model input."""
    width = max(20, shutil.get_terminal_size().columns)

    def emit(text):
        line = ''
        used = 0
        for char in text:
            size = 2 if unicodedata.east_asian_width(char) in ('W', 'F') else 1
            if used + size > width:
                print(line)
                line, used = '  ', 2
            line += char
            used += size
        print(line)

    changes = sum(a['text'] != b['text'] for a, b in zip(ref, hyp))
    emit(f'Pairs: {len(ref)}  Changed: {changes}')
    for index, (a, b) in enumerate(zip(ref, hyp), 1):
        status = 'same' if a['text'] == b['text'] else 'changed'
        emit(f'[{index}] {status}')
        for kind, unit in (('REF', a), ('OCR', b)):
            ident = json.dumps(unit['id'], ensure_ascii=False)
            text = json.dumps(unit['text'], ensure_ascii=False)
            emit(f'  {kind} {ident} {text}')


def check_ocr_result(messages, result):
    """Check a single-block replacement against the visible reference, offline."""
    if not isinstance(result, dict) or not isinstance(result.get('prediction'), str):
        raise ValueError('Expected the JSON record written by --output.')
    if result.get('limit_reached') is not False or result.get('eos') is not True:
        raise ValueError('Generation did not reach EOS. Retry with an appropriate limit and inspect the result.')
    blocks = ocr_blocks(messages)
    if blocks is None:
        raise ValueError('Expected an OCR_CORRECTION edit request.')
    ref, hyp = blocks
    changes = [(a, b) for a, b in zip(ref, hyp) if a['text'] != b['text']]
    if len(ref) != len(hyp) or len(changes) != 1:
        raise ValueError('This check requires aligned blocks with exactly one known difference.')
    source, candidate = changes[0]
    expected = dict(op='REPLACE', replacement=source['text'], target=candidate['id'])
    generated = json.loads(result['prediction'])
    if generated['schema'] != 'barbet.bgd.target/v2':
        raise ValueError('Unexpected target schema.')
    target = generated['target']
    if target['output_text'] != ''.join(unit['text'] for unit in ref):
        raise ValueError('Output text differs from the supplied OCR reference.')
    if target['action'] != dict(tool='EDIT', arguments=expected) or target['edit_operations'] != [expected]:
        raise ValueError('The edit does not match the changed candidate block.')
    if not {source['id'], candidate['id']}.issubset(target['evidence']):
        raise ValueError('The edit is missing the reference or candidate evidence ID.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--example', default=None, help='Bundled example name, e.g. ocr_correction')
    inputs.add_argument('--messages', type=Path, help='JSON messages array or example object')
    inputs.add_argument('--prompt', help='Plain instruction; free-form capability remains weak')
    inputs.add_argument('--ocr-pair', nargs=2, action='append', metavar=('REFERENCE', 'CANDIDATE'),
                        help='Use visible reference text and an OCR candidate for the edit task. Repeat for more blocks.')
    parser.add_argument('--model', default='OpenFormosa/barbet-1b-structured-sft')
    parser.add_argument('--revision', default='v0.1.1')
    parser.add_argument('--local-model', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-new-tokens', type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--inspect-ocr', action='store_true',
                        help='Compare aligned OCR units by ID in a narrow terminal without loading a model')
    parser.add_argument('--preview', action='store_true',
                        help='Validate and print the resolved input as JSON without downloading or running a model')
    parser.add_argument('--check-ocr-result', type=Path, metavar='RECORD',
                        help='Check a saved --output record against one known OCR edit, without loading a model')
    parser.add_argument('--list-examples', action='store_true', help='List available offline examples')
    args = parser.parse_args()
    examples = Path(__file__).resolve().parents[1] / 'examples'
    names = sorted(p.stem for p in examples.glob('*.json') if p.stem != 'index')
    if args.inspect_ocr and (args.preview or args.check_ocr_result or args.output or args.list_examples):
        parser.error('Use --inspect-ocr on its own with an OCR input.')
    if args.list_examples and (args.check_ocr_result or args.preview or args.output):
        parser.error('Use --list-examples on its own.')
    if args.list_examples:
        print('\n'.join(names))
        return
    if args.check_ocr_result and (args.preview or args.output):
        parser.error('--check-ocr-result reads an existing record. Omit --preview and --output.')
    if args.preview and args.output:
        parser.error('--output is for predictions. Redirect --preview stdout to save the input.')
    if args.prompt is not None:
        messages = [dict(role='system', content='請遵照要求，忠實使用提供的文字資訊。'),
                    dict(role='user', content=args.prompt)]
        default_limit = 256
    else:
        name = 'ocr_correction' if args.example is None else args.example
        if args.messages is None and name not in names:
            parser.error('Unknown example. Run --list-examples or use --messages PATH for your JSON.')
        path = args.messages or examples / (name + '.json')
        try:
            content = json.loads(path.read_text(encoding='utf-8-sig'))
        except json.JSONDecodeError as exc:
            parser.error(f'{path}: invalid JSON at line {exc.lineno}, column {exc.colno}')
        except (OSError, UnicodeError) as exc:
            parser.error(f'Cannot read {path} as UTF-8: {getattr(exc, "strerror", None) or exc}')
        if args.ocr_pair:
            try:
                messages = ocr_messages(content, args.ocr_pair)
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                parser.error(f'Cannot prepare OCR edit: {exc}')
        else:
            messages = content.get('messages') if isinstance(content, dict) else content
        default_limit = content.get('max_new_tokens', 1024) if isinstance(content, dict) else 1024
    if not isinstance(messages, list) or not messages:
        parser.error('Expected a nonempty messages array or an object containing messages.')
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or message.get('role') not in ('system', 'user', 'assistant'):
            parser.error(f'messages[{i}] needs a role of system, user or assistant.')
        if not isinstance(message.get('content'), str) or not message['content'].strip():
            parser.error(f'messages[{i}].content must be a nonempty string.')
    if messages[-1]['role'] != 'user':
        parser.error('The last message must have the user role.')
    limit = args.max_new_tokens if args.max_new_tokens is not None else default_limit
    if type(limit) is not int or limit <= 0:
        parser.error('max_new_tokens must be a positive integer. Use --max-new-tokens N to override.')
    try:
        blocks = ocr_blocks(messages)
    except ValueError as exc:
        parser.error(str(exc))
    if args.inspect_ocr:
        if blocks is None:
            parser.error('Use --ocr-pair or a structured OCR edit request with --inspect-ocr.')
        inspect_ocr(*blocks)
        return
    if args.preview:
        print(json.dumps(dict(messages=messages, max_new_tokens=limit), ensure_ascii=False, indent=2))
        return
    if args.check_ocr_result:
        try:
            result = json.loads(args.check_ocr_result.read_text(encoding='utf-8-sig'))
            check_ocr_result(messages, result)
        except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
            parser.exit(1, f'OCR check failed: {exc}\n')
        print('OCR edit, evidence IDs and output text match the supplied reference. Confidence was not checked.')
        return
    if args.device == 'cpu':
        # Optional CUDA dependencies can probe hardware during imports.
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from huggingface_hub import snapshot_download
    folder = (args.local_model.resolve() if args.local_model else
              Path(snapshot_download(args.model,revision=args.revision)))
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(4)
    sys.path.insert(0,str(folder))
    from load_barbet import load_barbet, generate_tokens
    model, tokenizer = load_barbet(folder,device=args.device)
    chat = AutoTokenizer.from_pretrained(folder,trust_remote_code=True,local_files_only=True)
    ids = chat.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=False)
    if len(ids)+limit > model.config.max_position_embeddings:
        parser.error('Prompt plus requested generation exceeds the configured context limit; input was not truncated.')
    generated = generate_tokens(model,ids,max_new_tokens=limit)
    eos = bool(generated and generated[-1]==model.config.eos_token_id)
    text = tokenizer.decode(generated[:-1] if eos else generated,skip_special_tokens=False)
    print(text)
    if not eos:
        print('Warning: output may be incomplete. Generation stopped without EOS.', file=sys.stderr)
    if messages[-1]['content'].startswith('BARBET_SFT_REQUEST_V3('):
        try:
            json.loads(text)
        except json.JSONDecodeError:
            print('Warning: structured prediction is not valid JSON.', file=sys.stderr)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        result = dict(model=args.model,resolved_revision=folder.name if not args.local_model else None,
                      local_model=str(folder) if args.local_model else None,
                      input_tokens=len(ids),generated_tokens=len(generated),eos=eos,
                      limit_reached=not eos and len(generated)==limit,decoding='greedy',prediction=text)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    main()

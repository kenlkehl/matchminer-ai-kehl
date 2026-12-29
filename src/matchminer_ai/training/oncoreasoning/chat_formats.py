"""How a teacher example is written in the student's own chat format, and read back.

    lfm3    <|im_start|>assistant\\n<think> | {reasoning}</think>{answer}<|im_end|>
    gemma4  <|turn>model\\n | <|channel>thought\\n{reasoning}\\n<channel|>{answer}<turn|>     (thinking on)
            <|turn>model\\n | {answer}<turn|>                                              (thinking off)

The text before the bar ends the prompt, which carries no loss; the text after it is the completion. The prompt is the
model's own chat template with a generation prompt, so serving with that template gives the model exactly the prompts
it was trained on. Gemma 4 (and MedGemma 2, which shares its template) turns thinking on in the system turn. An example
without reasoning is rendered with thinking off, so the model learns when to answer directly.
"""
import hashlib

GEMMA_THOUGHT, GEMMA_ANSWER = '<|channel>thought\n', '\n<channel|>'


def name(tokenizer):
    vocabulary = tokenizer.get_vocab()
    if '<|channel>' in vocabulary and '<turn|>' in vocabulary:
        return 'gemma4'
    if '<|im_end|>' in vocabulary and '</think>' in vocabulary:
        return 'lfm3'
    raise ValueError('no training format for this tokenizer (Gemma 4 / MedGemma 2 and LFM3 have one)')


def end_token(kind):
    return {'gemma4': '<turn|>', 'lfm3': '<|im_end|>'}[kind]


def render(kind, tokenizer, messages, reasoning, answer):
    """(prompt, completion) texts of one example."""
    thinking = bool(reasoning) or kind == 'lfm3'
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
    if kind == 'lfm3':
        return prompt, f'{reasoning}</think>{answer}<|im_end|>'
    return prompt, (GEMMA_THOUGHT + reasoning + GEMMA_ANSWER if reasoning else '') + answer + '<turn|>'


def split(kind, completion):
    """(reasoning, answer, finished) of a generated completion whose end token has been removed. ``finished`` is
    False when the reasoning never closed."""
    if kind == 'lfm3':
        reasoning, closed, answer = completion.partition('</think>')
        return reasoning, answer.strip(), bool(closed)
    if not completion.lstrip().startswith('<|channel>'):
        return '', completion.strip(), True
    reasoning, closed, answer = completion.partition('<channel|>')
    return reasoning.split('\n', 1)[-1].strip(), answer.strip(), bool(closed)


def fingerprint(tokenizer):
    """The identity of token ids and prompts: a data set can train any model whose tokenizer has the same one."""
    return hashlib.sha256((tokenizer.backend_tokenizer.to_str() + '\0' + str(tokenizer.chat_template)).encode()).hexdigest()

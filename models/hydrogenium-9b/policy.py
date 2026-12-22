"""Controller limits for the text prototype. No model modification."""
from dataclasses import dataclass

WINDOW=131_072
LONG_WINDOW=262_144
PROFILES={'low':512,'medium':2_048,'high':4_096,'max':12_288}
DEFAULT='medium'
FINAL=4_096  # includes the end-of-message token
CLOSE=(248069,271)  # </think> and a blank line in Qwen3.5
STOP=frozenset((248044,248046))


@dataclass(frozen=True)
class Budget:
    mode:str
    prompt_tokens:int
    remaining_thinking:int
    final_tokens:int
    max_input_tokens:int
    window:int


def plan(prompt_tokens,mode=DEFAULT,final_tokens=FINAL,spent=0,*,window=WINDOW):
    """Count a fully rendered prompt with all history, tool results and generation prefix."""
    if mode not in PROFILES:
        raise ValueError('Unknown reasoning mode')
    if any(type(v) is not int for v in (prompt_tokens,final_tokens,spent,window)):
        raise TypeError('Integer token counts required')
    if window not in (WINDOW,LONG_WINDOW):
        raise ValueError('Choose the standard or extended context explicitly')
    if min(prompt_tokens,spent)<0 or final_tokens<1 or spent>PROFILES[mode]:
        raise ValueError('Invalid token count')
    remaining=PROFILES[mode]-spent
    ceiling=window-final_tokens-len(CLOSE)-remaining
    if prompt_tokens>ceiling:
        raise ValueError(f'Prompt exceeds the reserved window by {prompt_tokens-ceiling} tokens')
    return Budget(mode,prompt_tokens,remaining,final_tokens,ceiling,window)


def gate(n_used,next_id,limit):
    """Decide how to leave a thinking segment. This function never emits reasoning text."""
    if not 0<=n_used<=limit:
        raise ValueError('Invalid reasoning counter')
    if next_id==CLOSE[0]:
        return 'natural'
    if next_id in STOP:
        return 'bad_stop'
    return 'force' if n_used==limit else 'continue'

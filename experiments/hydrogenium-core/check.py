"""Пересчёт H9-R1 и H9-Core-1 по опубликованным метрикам, Python 3.9+."""
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / (name + '.json')).read_text(encoding='utf-8'))


def count(flags, n):
    assert len(flags) == n and set(flags) <= {'0', '1'}
    return flags.count('1')


def residual():
    data = read('residual')
    methods = data['methods']
    assert len(methods) * len(data['seeds']) * 8 == data['updates'] == 168
    assert 1152 * 4096 * 8 == 1144 * 4096 * 8 + 64 * 4096 == data['trainable']
    plain = methods['plain']
    base = ''.join(plain['correct'])
    print('H9-R1        верные/216  тройки/72  NLL     MC       мс/токен  прирост времени')
    passing = []
    for name, row in methods.items():
        assert len(row['correct']) == len(row['nll']) == len(row['mc_hits']) == 3
        hits = sum(count(s, 72) for s in row['correct'])
        s = ''.join(row['correct'])
        triples = sum(s[i:i+3] == '111' for i in range(0, 216, 3))
        samples = row['ms_per_token']
        assert len(samples) == 3 and all(len(v) == 7 for v in samples.values())
        ms = median(median(v) for v in samples.values())
        ratio = median(median(v) / median(plain['ms_per_token'][k]) for k, v in samples.items())
        mc = mean(row['mc_hits']) / 96
        print(f"{name:12} {hits:5} {triples:10} {mean(row['nll']):10.4f} {mc:8.2%} {ms:10.3f} {ratio-1:+10.2%}")
        if name == 'blocks':
            wins = sum(a == '1' and b == '0' for a, b in zip(s, base))
            losses = sum(a == '0' and b == '1' for a, b in zip(s, base))
            assert (wins, losses, hits, triples) == (3, 2, 123, 16)
        if name == 'plain':
            assert (hits, triples) == (122, 18)
        bounds = row['interval_995_pp']
        assert set(bounds) == {'plain', 'norm'}
        if all(lo > 0 for lo, hi in bounds.values()) and ratio <= 1.10 and mc >= mean(plain['mc_hits'])/96 - .02:
            passing.append(name)
    assert not passing


def text_and_context(data):
    print('\nH9-Core-1           top-1       ΔNLL    MC/192  исправлено/потеряно')
    base = data['mc']['base']
    order = list(base)
    assert len(order) == 4 and len(data['source_order']) == 6
    flags = ''.join(base[t] for t in order)
    assert count(flags, 192) == 137
    for mode, scores in data['text'].items():
        n = sum(scores['n'])
        aligned = mode.startswith('mtp') or mode == 'trunk_aligned'
        assert scores['n'] == [1023 if aligned else 1024] * 6
        ref = data['text']['trunk_aligned' if aligned else 'base']
        dnll = mean(scores['nll']) - mean(ref['nll'])
        print(f"{mode:17} {sum(scores['same'])/n:8.2%} {dnll:+10.5f}", end='')
        if mode not in data['mc']:
            print()
            continue
        row = data['mc'][mode]
        hits = sum(count(row[t], 48) for t in order)
        s = ''.join(row[t] for t in order)
        wins = sum(a == '1' and b == '0' for a, b in zip(s, flags))
        losses = sum(a == '0' and b == '1' for a, b in zip(s, flags))
        print(f' {hits:7} {wins:8}/{losses}')
        assert hits == 137 + wins - losses
    assert max(sum(v.count('1') for v in data['mc'][k].values()) for k in ('tie_e','tie_h','mean')) == 71
    print('\nПоиск и обновления             верно      NLL')
    for series, rows in data['context'].items():
        assert len(rows) == (4 if series == 'long' else 8)
        for key, r in rows.items():
            hits = count(r['correct'], 9)
            assert len(r['nll']) == 9
            print(f"{series:10} {key:17} {hits:5}/9 {mean(r['nll']):9.4f}")


def speed(data):
    gen = data['generation']
    cases = data['decode']
    n = gen['new_tokens']
    total = n * len(cases)
    assert (gen['prompt_tokens'], n, len(cases)) == (512, 96, 6)
    print('\nГенерация          обычная       MTP')
    for name, r in cases.items():
        assert len(r['greedy_seconds']) == len(r['mtp_seconds']) == gen['repeats'] == 3
        assert r['rounds'] + r['accepted'] == n + r['excess']
        assert r['agreement_two_positions'] == n
        print(f"{name:17} {n/median(r['greedy_seconds']):8.2f} {n/median(r['mtp_seconds']):9.2f}")
    rates = [total / sum(median(r[k+'_seconds']) for r in cases.values()) for k in ('greedy', 'mtp')]
    print(f'Всего токенов/с   {rates[0]:8.2f} {rates[1]:9.2f}  {rates[1]/rates[0]-1:+.1%}')
    proposals = sum(r['rounds'] for r in cases.values())
    accepted = sum(r['accepted'] for r in cases.values())
    print(f'Принято {accepted}/{proposals} ({accepted/proposals:.2%})')
    differences = [sum(len(r['differences_on_mtp_prefixes'][k]) for r in cases.values())
                   for k in ('ordinary','single','single_gqa')]
    same = sum(r['free_greedy_common_prefix'] == n for r in cases.values())
    print(f'Расхождения на {total} позициях по трём контролям {differences}, одинаковые продолжения {same}/6')
    assert differences == [6, 6, 3] and same == 1 and (accepted, proposals) == (268, 309)


def budget(data):
    cfg = read('decision')
    opt = cfg['mtp']
    inv = data['inventory']
    main = inv['sizes']['text'] + inv['extra_twindelta']
    all_params = main + inv['sizes']['mtp']
    assert main == cfg['parameters']['main_text'] == 8963240448
    assert all_params == cfg['parameters']['with_optional_mtp'] == 9206531072
    vocab = cfg['vocabulary']
    assert vocab['vocab_size'] * vocab['embedding_dim'] == vocab['parameters_per_table']
    rope = cfg['positional_encoding']
    assert rope['rotated_dim'] == rope['head_dim'] * rope['rope_parameters']['partial_rotary_factor']
    kv = rope['context_target_tokens'] * 2 * 2 * cfg['attention']['kv_heads_gqa'] * rope['head_dim']
    assert kv == opt['extra_kv_bytes_at_131072_bf16']
    print(f"Параметры {main:,}, с MTP {all_params:,}. KV на 128К {kv*len(rope['layers_one_based'])/2**30:.0f} ГиБ + {kv/2**20:.0f} МиБ.")


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Для проверки запустите Python без -O.')
    src = read('results')
    residual()
    text_and_context(src)
    speed(src)
    budget(src)

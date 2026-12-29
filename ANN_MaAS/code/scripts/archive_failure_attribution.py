"""Offline attribution archive with four explicitly defined evaluation populations."""
import json
from collections import Counter
from pathlib import Path

from src.failure_attribution import load_normalized_records, score_attributions

METHODS = ('all_at_once', 'binary_search', 'step_by_step')
VERSIONS = ('原数据版', '实际表现版', '标准评判版', '统一量化版')
RUNS = [
    ('DeepSeek 1', 'results/formal_', '历史custom JSON'),
    ('DeepSeek 2', 'results/deepseek_paper_rerun1/', 'Appendix G；无六次修正'),
    ('DeepSeek 3', 'results/deepseek_paper_run3/', 'Appendix G；六次修正；step使用替换重跑'),
    *[(f'Qwen {i}', f'results/qwen7b_1m_paper_run{i}/',
       'Appendix G；'+('无六次修正' if i == 1 else '六次修正')) for i in range(1, 4)],
    *[(f'Gemma {i}', f'results/gemma3_4b_paper_run{i}/', 'Appendix G；六次修正') for i in range(1, 4)],
    ('Qwen+ 1', 'results/qwen37_plus_paper_run1/', 'Appendix G；Qwen3.7-plus；显式关闭思考；六次修正；step使用独立替换run'),
    ('Qwen+ 2', 'results/qwen37_plus_paper_run2/', 'Appendix G；Qwen3.7-plus；显式关闭思考；六次修正；step按有效替换标记选择'),
]


def key(row):
    return row.get('source_subset'), row['question_id']


def align_checkpoint(records, rows):
    """Recover missing legacy subsets only from complete verified source ordering."""
    if any(r.get('source_subset') is None for r in rows):
        if len(rows) != len(records) or any(
            r['question_id'] != g['question_id'] or
            r.get('source_subset') not in (None, g.get('source_subset'))
            for r, g in zip(rows, records)
        ):
            raise ValueError('Legacy subset alignment is ambiguous.')
        rows = [dict(r, source_subset=g.get('source_subset')) for r, g in zip(rows, records)]
    latest = {}
    for row in rows:
        k = key(row)
        if latest.get(k, {}).get('status') != 'ok':
            latest[k] = row
    expected = {key(r) for r in records}
    if len(expected) != len(records) or set(latest) != expected:
        raise ValueError('Checkpoint must cover exactly the selected composite keys.')
    return latest


def populations(failures):
    """Return exclusion sets by (run, strategy, version)."""
    global_union = set().union(*failures.values())
    run_unions = {}
    for (run, _), failed in failures.items():
        run_unions.setdefault(run, set()).update(failed)
    return {(run, method, version): excluded
            for (run, method), failed in failures.items()
            for version, excluded in zip(VERSIONS, (set(), failed, run_unions[run], global_union))}


def fmt(metric):
    return f"{metric['correct']}/{metric['valid']} ({metric['accuracy']:.2%})" if metric['valid'] else '0/0（不可计算）'


def main():
    records = load_normalized_records(Path('data/processed/who_when_normalized.jsonl'))
    groups, failures = {}, {}
    for label, prefix, protocol in RUNS:
        for method in METHODS:
            path = Path(prefix+method+'.jsonl')
            if label == 'DeepSeek 3' and method == 'step_by_step':
                marker = Path('results/deepseek_run3_step_replacement1/ACCEPTED.json')
                if not marker.exists():
                    raise ValueError('Required DeepSeek replacement has not ended.')
                path = marker.parent/'step_by_step.jsonl'
            if label == 'Qwen+ 1' and method == 'step_by_step':
                path = Path('results/qwen37_plus_step_rerun1/step_by_step.jsonl')
            if label == 'Qwen+ 2' and method == 'step_by_step':
                marker = Path('results/qwen37_plus_run2_step_replacement1/ACCEPTED.json')
                if marker.exists():
                    path = marker.parent/'step_by_step.jsonl'
            rows = align_checkpoint(records, load_normalized_records(path))
            events = load_normalized_records(path.with_suffix('.usage.jsonl'))
            failures[label, method] = {k for k, r in rows.items() if r['status'] != 'ok'}
            groups[label, method] = {'rows': rows, 'path': path, 'protocol': protocol, 'events': events}
    masks = populations(failures)
    output = {'failure_definition': 'final checkpoint status != ok; successful recovery takes precedence',
              'sample_key': ['source_subset', 'question_id'], 'versions': {}, 'failure_sets': {}}
    lines = ['# Failure Attribution', '',
        f'DeepSeek、Qwen、Gemma各三轮，加Qwen+两轮，共{len(RUNS)}轮、{len(groups)}组策略结果。原始文件保留原位；本报告为离线重算，没有新模型请求。', '',
        '## 评判口径', '',
        '用户列出的四种版本分别计算如下。单元格为正确数/评判分母（准确率）；剔除样本后同时重新计算分子，不能只缩小分母。', '',
        '| 版本 | 从该策略评判集合剔除的样本 |', '|---|---|',
        '| 原数据版 | 不剔除输出失败；失败预测按错计 |',
        '| 实际表现版 | 该轮、该策略最终输出失败样本 |',
        '| 标准评判版 | 该轮三种策略失败样本并集；三策略均剔除 |',
        f'| 统一量化版 | 本归档全部{len(groups)}组策略失败样本并集；所有组均剔除 |', '',
        '失败定义：按(source_subset, question_id)合并checkpoint，成功恢复优先：存在ok时保留成功记录，否则取最后失败记录；合并后status非ok（包括error、retry_exhausted等）计输出失败。不把诊断请求当成额外样本。追加checkpoint可能多于184行，归档以184个唯一复合键为准。', '',
        '历史status=ok但含空agent/step的记录不追溯改判为输出失败，它们仍由评分器按错误预测处理；因此本报告的失败集合是运行状态口径，不是统一解析器重新验收口径。原数据agent分母184、step分母181；3条越界gold step在四版中均不参与step评分。剔除集合若含这些gold异常，step分母的减少量可能少于agent分母。', '',
        '后三版是成功输出条件下的描述性分析；过滤容易失败的样本可能提高成绩，不能替代原数据版的端到端表现。统一样本集合也不能消除不同提示词/实现/重试协议差异。', '',
        '## 失败集合规模', '',
        '| 轮次 | all-at-once失败 | binary失败 | step失败 | 本轮失败并集 | 本轮共同保留 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, _, _ in RUNS:
        union = set().union(*(failures[label, m] for m in METHODS))
        lines.append('| '+' | '.join([label, *(str(len(failures[label,m])) for m in METHODS), str(len(union)), str(len(records)-len(union))])+' |')
    global_union = set().union(*failures.values())
    lines += ['', f'统一量化版：全局失败并集 **{len(global_union)}** 条，所有策略共同保留 **{len(records)-len(global_union)}** 条样本。', '']
    for version in VERSIONS:
        lines += [f'## {version}', '',
                  '| 轮次 | 策略 | 剔除样本数 | Agent accuracy | Step exact | Step ±1 | Step ±2 |',
                  '|---|---|---:|---:|---:|---:|---:|']
        output['versions'][version] = {}
        for (label, method), group in groups.items():
            excluded = masks[label, method, version]
            pairs = [(g, group['rows'][key(g)].get('prediction', {})
                      if group['rows'][key(g)]['status'] == 'ok' else {})
                     for g in records if key(g) not in excluded]
            metrics = score_attributions(pairs)
            output['versions'][version][label+' / '+method] = {'excluded_count': len(excluded), 'metrics': metrics,
                'excluded_samples': [dict(source_subset=s, question_id=q) for s,q in sorted(excluded)]}
            lines.append('| '+' | '.join([label, method, str(len(excluded)), fmt(metrics['agent']),
                fmt(metrics['step_exact']), fmt(metrics['step_tolerance']['1']), fmt(metrics['step_tolerance']['2'])])+' |')
        lines += ['']
    lines += ['## 请求用量与原始文件', '',
              '筛选评判样本不会退回已发生的请求或费用。以下仍列原运行全部usage，未知usage预留并非实际账单。', '',
              '| 轮次 | 策略 | 最终状态 | 请求数 | 输入tokens | 输出tokens | 估算CNY | 原始文件 |',
              '|---|---|---|---:|---:|---:|---:|---|']
    for (label, method), group in groups.items():
        path, events = group['path'], group['events']
        links = ' · '.join(f'[{title}]({path.with_suffix(suffix).as_posix()})' for suffix,title in
                           (('.jsonl','checkpoint'),('.usage.jsonl','usage'),('.config.json','config')))
        counts = Counter(r['status'] for r in group['rows'].values())
        lines.append('| '+' | '.join([label, method, ', '.join(f'{k}={v}' for k,v in counts.items()), str(len(events)),
            f"{sum(e.get('prompt_tokens',0) for e in events):,}", f"{sum(e.get('completion_tokens',0) for e in events):,}",
            f"{sum(e.get('estimated_cost_cny',0) for e in events):.6f}", links])+' |')
        output['failure_sets'][label+' / '+method] = [dict(source_subset=s, question_id=q) for s,q in sorted(failures[label,method])]
    lines += ['', '## 协议与替换记录', '',
        'DeepSeek模型deepseek-flash；Qwen为myaniu/qwen2.5-1m:7b-instruct-q4_K_M；Gemma为gemma3:4b。Gemma三轮数据使用原始checkpoint重新评分，纠正早期报告all-at-once Step ±2的抄录错误：83/181（45.86%）。', '',
        'DeepSeek第三轮step-by-step采用deepseek_run3_step_replacement1；原含112条请求错误的旧结果按用户要求弃用，不进入27组失败并集，旧费用与记录仍保留审计。替换重跑有6次transport error，未知用量按预留记账。', '',
        'DeepSeek第一次是历史custom JSON，prompt provenance不完整；第二次binary search有step-0退化。当前binary区间语义仍待审计。Qwen第一次与后两轮最终校验及修正规则不同。Gemma单条smoke输出格式未通过；全量包含六次修正。Qwen+第二轮旧step-by-step有96个HTTP 400 invalid_parameter_error；替换被接受前仍使用旧结果，替换被接受后该数字仅描述被弃用的历史运行。不能将请求失败简单解释为模型回答错误；失败按端到端主分母计错，但需在解读中单列。诊断请求计入所属运行的provider用量，不计新增样本。温度0的独立重复运行不能当作不同随机种子的统计独立证据。', '',
        '| 轮次 | 协议 |', '|---|---|', *[f'| {label} | {protocol} |' for label,_,protocol in RUNS], '',
        'Qwen+1的step采用qwen37_plus_step_rerun1，旧含129条传输错误的step不参与评分或失败并集。Qwen+2 step现采用qwen37_plus_run2_step_replacement1完整覆盖替换，旧第二轮step仅作历史审计，不参与当前评分或失败并集。替换结果46/184成功、138/184 retry_exhausted；该历史HTTP 400归因仍未确定。替换run的usage单独列示；已弃用运行的历史用量和费用不与之合并，也不会因替换而退回。', '',
        '机器可读四版指标、逐组失败集合和每版剔除样本列表见 [failure_attribution_versions.json](results/failure_attribution_versions.json)。']
    Path('results/failure_attribution_versions.json').write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    Path('Failure Attribution.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'Archived {len(RUNS)} runs / {len(RUNS)*len(METHODS)} strategy groups / 4 versions. Global excluded: {len(global_union)}; retained: {len(records)-len(global_union)}. Model requests: 0')


if __name__ == '__main__':
    main()

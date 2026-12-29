# Failure Attribution

DeepSeek、Qwen、Gemma各三轮，加Qwen+两轮，共11轮、33组策略结果。原始文件保留原位；本报告为离线重算，没有新模型请求。

| 版本 | 从该策略评判集合剔除的样本 |
|---|---|
| 原数据版 | 不剔除输出失败；失败预测按错计 |
| 实际表现版 | 该轮、该策略最终输出失败样本 |
| 标准评判版 | 该轮三种策略失败样本并集；三策略均剔除 |
| 统一量化版 | 本归档全部33组策略失败样本并集；所有组均剔除 |

失败定义：按(source_subset, question_id)合并checkpoint，成功恢复优先：存在ok时保留成功记录，否则取最后失败记录；合并后status非ok（包括error、retry_exhausted等）计输出失败。不把诊断请求当成额外样本。追加checkpoint可能多于184行，归档以184个唯一复合键为准。

历史status=ok但含空agent/step的记录不追溯改判为输出失败，它们仍由评分器按错误预测处理；因此本报告的失败集合是运行状态口径，不是统一解析器重新验收口径。原数据agent分母184、step分母181；3条越界gold step在四版中均不参与step评分。剔除集合若含这些gold异常，step分母的减少量可能少于agent分母。

后三版是成功输出条件下的描述性分析；过滤容易失败的样本可能提高成绩，不能替代原数据版的端到端表现。统一样本集合也不能消除不同提示词/实现/重试协议差异。

## 失败集合规模

| 轮次 | all-at-once失败 | binary失败 | step失败 | 本轮失败并集 | 本轮共同保留 |
|---|---:|---:|---:|---:|---:|
| DeepSeek 1 | 0 | 1 | 0 | 1 | 183 |
| DeepSeek 2 | 3 | 0 | 0 | 3 | 181 |
| DeepSeek 3 | 1 | 0 | 40 | 41 | 143 |
| Qwen 1 | 15 | 0 | 0 | 15 | 169 |
| Qwen 2 | 14 | 6 | 7 | 25 | 159 |
| Qwen 3 | 14 | 8 | 7 | 27 | 157 |
| Gemma 1 | 24 | 13 | 48 | 69 | 115 |
| Gemma 2 | 24 | 13 | 48 | 69 | 115 |
| Gemma 3 | 24 | 13 | 48 | 69 | 115 |
| Qwen+ 1 | 2 | 11 | 137 | 139 | 45 |
| Qwen+ 2 | 3 | 14 | 138 | 143 | 41 |

统一量化版：全局失败并集 **173** 条，所有策略共同保留 **11** 条样本。

## 原数据版

| 轮次 | 策略 | 剔除样本数 | Agent accuracy | Step exact | Step ±1 | Step ±2 |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek 1 | all_at_once | 0 | 93/184 (50.54%) | 64/181 (35.36%) | 86/181 (47.51%) | 107/181 (59.12%) |
| DeepSeek 1 | binary_search | 0 | 93/184 (50.54%) | 47/181 (25.97%) | 80/181 (44.20%) | 101/181 (55.80%) |
| DeepSeek 1 | step_by_step | 0 | 105/184 (57.07%) | 40/181 (22.10%) | 77/181 (42.54%) | 98/181 (54.14%) |
| DeepSeek 2 | all_at_once | 0 | 111/184 (60.33%) | 39/181 (21.55%) | 83/181 (45.86%) | 108/181 (59.67%) |
| DeepSeek 2 | binary_search | 0 | 61/184 (33.15%) | 19/181 (10.50%) | 55/181 (30.39%) | 66/181 (36.46%) |
| DeepSeek 2 | step_by_step | 0 | 83/184 (45.11%) | 44/181 (24.31%) | 77/181 (42.54%) | 94/181 (51.93%) |
| DeepSeek 3 | all_at_once | 0 | 112/184 (60.87%) | 32/181 (17.68%) | 81/181 (44.75%) | 105/181 (58.01%) |
| DeepSeek 3 | binary_search | 0 | 84/184 (45.65%) | 22/181 (12.15%) | 59/181 (32.60%) | 75/181 (41.44%) |
| DeepSeek 3 | step_by_step | 0 | 84/184 (45.65%) | 45/181 (24.86%) | 60/181 (33.15%) | 75/181 (41.44%) |
| Qwen 1 | all_at_once | 0 | 105/184 (57.07%) | 22/181 (12.15%) | 62/181 (34.25%) | 84/181 (46.41%) |
| Qwen 1 | binary_search | 0 | 73/184 (39.67%) | 30/181 (16.57%) | 70/181 (38.67%) | 89/181 (49.17%) |
| Qwen 1 | step_by_step | 0 | 56/184 (30.43%) | 20/181 (11.05%) | 49/181 (27.07%) | 62/181 (34.25%) |
| Qwen 2 | all_at_once | 0 | 105/184 (57.07%) | 22/181 (12.15%) | 62/181 (34.25%) | 84/181 (46.41%) |
| Qwen 2 | binary_search | 0 | 89/184 (48.37%) | 33/181 (18.23%) | 65/181 (35.91%) | 83/181 (45.86%) |
| Qwen 2 | step_by_step | 0 | 76/184 (41.30%) | 30/181 (16.57%) | 59/181 (32.60%) | 73/181 (40.33%) |
| Qwen 3 | all_at_once | 0 | 105/184 (57.07%) | 22/181 (12.15%) | 62/181 (34.25%) | 84/181 (46.41%) |
| Qwen 3 | binary_search | 0 | 88/184 (47.83%) | 33/181 (18.23%) | 65/181 (35.91%) | 83/181 (45.86%) |
| Qwen 3 | step_by_step | 0 | 76/184 (41.30%) | 30/181 (16.57%) | 59/181 (32.60%) | 73/181 (40.33%) |
| Gemma 1 | all_at_once | 0 | 77/184 (41.85%) | 14/181 (7.73%) | 53/181 (29.28%) | 83/181 (45.86%) |
| Gemma 1 | binary_search | 0 | 78/184 (42.39%) | 23/181 (12.71%) | 62/181 (34.25%) | 78/181 (43.09%) |
| Gemma 1 | step_by_step | 0 | 64/184 (34.78%) | 31/181 (17.13%) | 52/181 (28.73%) | 69/181 (38.12%) |
| Gemma 2 | all_at_once | 0 | 77/184 (41.85%) | 14/181 (7.73%) | 53/181 (29.28%) | 83/181 (45.86%) |
| Gemma 2 | binary_search | 0 | 78/184 (42.39%) | 23/181 (12.71%) | 62/181 (34.25%) | 78/181 (43.09%) |
| Gemma 2 | step_by_step | 0 | 64/184 (34.78%) | 31/181 (17.13%) | 52/181 (28.73%) | 69/181 (38.12%) |
| Gemma 3 | all_at_once | 0 | 77/184 (41.85%) | 14/181 (7.73%) | 53/181 (29.28%) | 83/181 (45.86%) |
| Gemma 3 | binary_search | 0 | 78/184 (42.39%) | 23/181 (12.71%) | 62/181 (34.25%) | 78/181 (43.09%) |
| Gemma 3 | step_by_step | 0 | 64/184 (34.78%) | 31/181 (17.13%) | 52/181 (28.73%) | 69/181 (38.12%) |
| Qwen+ 1 | all_at_once | 0 | 116/184 (63.04%) | 24/181 (13.26%) | 88/181 (48.62%) | 108/181 (59.67%) |
| Qwen+ 1 | binary_search | 0 | 68/184 (36.96%) | 23/181 (12.71%) | 42/181 (23.20%) | 65/181 (35.91%) |
| Qwen+ 1 | step_by_step | 0 | 20/184 (10.87%) | 8/181 (4.42%) | 17/181 (9.39%) | 18/181 (9.94%) |
| Qwen+ 2 | all_at_once | 0 | 117/184 (63.59%) | 23/181 (12.71%) | 86/181 (47.51%) | 109/181 (60.22%) |
| Qwen+ 2 | binary_search | 0 | 67/184 (36.41%) | 20/181 (11.05%) | 40/181 (22.10%) | 63/181 (34.81%) |
| Qwen+ 2 | step_by_step | 0 | 24/184 (13.04%) | 11/181 (6.08%) | 18/181 (9.94%) | 19/181 (10.50%) |

## 实际表现版

| 轮次 | 策略 | 剔除样本数 | Agent accuracy | Step exact | Step ±1 | Step ±2 |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek 1 | all_at_once | 0 | 93/184 (50.54%) | 64/181 (35.36%) | 86/181 (47.51%) | 107/181 (59.12%) |
| DeepSeek 1 | binary_search | 1 | 93/183 (50.82%) | 47/180 (26.11%) | 80/180 (44.44%) | 101/180 (56.11%) |
| DeepSeek 1 | step_by_step | 0 | 105/184 (57.07%) | 40/181 (22.10%) | 77/181 (42.54%) | 98/181 (54.14%) |
| DeepSeek 2 | all_at_once | 3 | 111/181 (61.33%) | 39/179 (21.79%) | 83/179 (46.37%) | 108/179 (60.34%) |
| DeepSeek 2 | binary_search | 0 | 61/184 (33.15%) | 19/181 (10.50%) | 55/181 (30.39%) | 66/181 (36.46%) |
| DeepSeek 2 | step_by_step | 0 | 83/184 (45.11%) | 44/181 (24.31%) | 77/181 (42.54%) | 94/181 (51.93%) |
| DeepSeek 3 | all_at_once | 1 | 112/183 (61.20%) | 32/180 (17.78%) | 81/180 (45.00%) | 105/180 (58.33%) |
| DeepSeek 3 | binary_search | 0 | 84/184 (45.65%) | 22/181 (12.15%) | 59/181 (32.60%) | 75/181 (41.44%) |
| DeepSeek 3 | step_by_step | 40 | 84/144 (58.33%) | 45/141 (31.91%) | 60/141 (42.55%) | 75/141 (53.19%) |
| Qwen 1 | all_at_once | 15 | 105/169 (62.13%) | 22/166 (13.25%) | 62/166 (37.35%) | 84/166 (50.60%) |
| Qwen 1 | binary_search | 0 | 73/184 (39.67%) | 30/181 (16.57%) | 70/181 (38.67%) | 89/181 (49.17%) |
| Qwen 1 | step_by_step | 0 | 56/184 (30.43%) | 20/181 (11.05%) | 49/181 (27.07%) | 62/181 (34.25%) |
| Qwen 2 | all_at_once | 14 | 105/170 (61.76%) | 22/167 (13.17%) | 62/167 (37.13%) | 84/167 (50.30%) |
| Qwen 2 | binary_search | 6 | 89/178 (50.00%) | 33/175 (18.86%) | 65/175 (37.14%) | 83/175 (47.43%) |
| Qwen 2 | step_by_step | 7 | 76/177 (42.94%) | 30/174 (17.24%) | 59/174 (33.91%) | 73/174 (41.95%) |
| Qwen 3 | all_at_once | 14 | 105/170 (61.76%) | 22/167 (13.17%) | 62/167 (37.13%) | 84/167 (50.30%) |
| Qwen 3 | binary_search | 8 | 88/176 (50.00%) | 33/173 (19.08%) | 65/173 (37.57%) | 83/173 (47.98%) |
| Qwen 3 | step_by_step | 7 | 76/177 (42.94%) | 30/174 (17.24%) | 59/174 (33.91%) | 73/174 (41.95%) |
| Gemma 1 | all_at_once | 24 | 77/160 (48.12%) | 14/157 (8.92%) | 53/157 (33.76%) | 83/157 (52.87%) |
| Gemma 1 | binary_search | 13 | 78/171 (45.61%) | 23/168 (13.69%) | 62/168 (36.90%) | 78/168 (46.43%) |
| Gemma 1 | step_by_step | 48 | 64/136 (47.06%) | 31/134 (23.13%) | 52/134 (38.81%) | 69/134 (51.49%) |
| Gemma 2 | all_at_once | 24 | 77/160 (48.12%) | 14/157 (8.92%) | 53/157 (33.76%) | 83/157 (52.87%) |
| Gemma 2 | binary_search | 13 | 78/171 (45.61%) | 23/168 (13.69%) | 62/168 (36.90%) | 78/168 (46.43%) |
| Gemma 2 | step_by_step | 48 | 64/136 (47.06%) | 31/134 (23.13%) | 52/134 (38.81%) | 69/134 (51.49%) |
| Gemma 3 | all_at_once | 24 | 77/160 (48.12%) | 14/157 (8.92%) | 53/157 (33.76%) | 83/157 (52.87%) |
| Gemma 3 | binary_search | 13 | 78/171 (45.61%) | 23/168 (13.69%) | 62/168 (36.90%) | 78/168 (46.43%) |
| Gemma 3 | step_by_step | 48 | 64/136 (47.06%) | 31/134 (23.13%) | 52/134 (38.81%) | 69/134 (51.49%) |
| Qwen+ 1 | all_at_once | 2 | 116/182 (63.74%) | 24/179 (13.41%) | 88/179 (49.16%) | 108/179 (60.34%) |
| Qwen+ 1 | binary_search | 11 | 68/173 (39.31%) | 23/170 (13.53%) | 42/170 (24.71%) | 65/170 (38.24%) |
| Qwen+ 1 | step_by_step | 137 | 20/47 (42.55%) | 8/47 (17.02%) | 17/47 (36.17%) | 18/47 (38.30%) |
| Qwen+ 2 | all_at_once | 3 | 117/181 (64.64%) | 23/178 (12.92%) | 86/178 (48.31%) | 109/178 (61.24%) |
| Qwen+ 2 | binary_search | 14 | 67/170 (39.41%) | 20/167 (11.98%) | 40/167 (23.95%) | 63/167 (37.72%) |
| Qwen+ 2 | step_by_step | 138 | 24/46 (52.17%) | 11/46 (23.91%) | 18/46 (39.13%) | 19/46 (41.30%) |

## 标准评判版

| 轮次 | 策略 | 剔除样本数 | Agent accuracy | Step exact | Step ±1 | Step ±2 |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek 1 | all_at_once | 1 | 92/183 (50.27%) | 63/180 (35.00%) | 85/180 (47.22%) | 106/180 (58.89%) |
| DeepSeek 1 | binary_search | 1 | 93/183 (50.82%) | 47/180 (26.11%) | 80/180 (44.44%) | 101/180 (56.11%) |
| DeepSeek 1 | step_by_step | 1 | 105/183 (57.38%) | 40/180 (22.22%) | 77/180 (42.78%) | 98/180 (54.44%) |
| DeepSeek 2 | all_at_once | 3 | 111/181 (61.33%) | 39/179 (21.79%) | 83/179 (46.37%) | 108/179 (60.34%) |
| DeepSeek 2 | binary_search | 3 | 60/181 (33.15%) | 18/179 (10.06%) | 54/179 (30.17%) | 65/179 (36.31%) |
| DeepSeek 2 | step_by_step | 3 | 80/181 (44.20%) | 44/179 (24.58%) | 77/179 (43.02%) | 94/179 (52.51%) |
| DeepSeek 3 | all_at_once | 41 | 86/143 (60.14%) | 23/140 (16.43%) | 58/140 (41.43%) | 75/140 (53.57%) |
| DeepSeek 3 | binary_search | 41 | 62/143 (43.36%) | 17/140 (12.14%) | 47/140 (33.57%) | 59/140 (42.14%) |
| DeepSeek 3 | step_by_step | 41 | 83/143 (58.04%) | 45/140 (32.14%) | 60/140 (42.86%) | 75/140 (53.57%) |
| Qwen 1 | all_at_once | 15 | 105/169 (62.13%) | 22/166 (13.25%) | 62/166 (37.35%) | 84/166 (50.60%) |
| Qwen 1 | binary_search | 15 | 67/169 (39.64%) | 25/166 (15.06%) | 61/166 (36.75%) | 77/166 (46.39%) |
| Qwen 1 | step_by_step | 15 | 55/169 (32.54%) | 19/166 (11.45%) | 45/166 (27.11%) | 57/166 (34.34%) |
| Qwen 2 | all_at_once | 25 | 98/159 (61.64%) | 21/156 (13.46%) | 60/156 (38.46%) | 80/156 (51.28%) |
| Qwen 2 | binary_search | 25 | 80/159 (50.31%) | 28/156 (17.95%) | 56/156 (35.90%) | 72/156 (46.15%) |
| Qwen 2 | step_by_step | 25 | 70/159 (44.03%) | 27/156 (17.31%) | 52/156 (33.33%) | 64/156 (41.03%) |
| Qwen 3 | all_at_once | 27 | 96/157 (61.15%) | 21/154 (13.64%) | 60/154 (38.96%) | 80/154 (51.95%) |
| Qwen 3 | binary_search | 27 | 79/157 (50.32%) | 28/154 (18.18%) | 56/154 (36.36%) | 72/154 (46.75%) |
| Qwen 3 | step_by_step | 27 | 69/157 (43.95%) | 27/154 (17.53%) | 52/154 (33.77%) | 64/154 (41.56%) |
| Gemma 1 | all_at_once | 69 | 57/115 (49.57%) | 11/113 (9.73%) | 41/113 (36.28%) | 64/113 (56.64%) |
| Gemma 1 | binary_search | 69 | 50/115 (43.48%) | 15/113 (13.27%) | 48/113 (42.48%) | 55/113 (48.67%) |
| Gemma 1 | step_by_step | 69 | 54/115 (46.96%) | 27/113 (23.89%) | 46/113 (40.71%) | 60/113 (53.10%) |
| Gemma 2 | all_at_once | 69 | 57/115 (49.57%) | 11/113 (9.73%) | 41/113 (36.28%) | 64/113 (56.64%) |
| Gemma 2 | binary_search | 69 | 50/115 (43.48%) | 15/113 (13.27%) | 48/113 (42.48%) | 55/113 (48.67%) |
| Gemma 2 | step_by_step | 69 | 54/115 (46.96%) | 27/113 (23.89%) | 46/113 (40.71%) | 60/113 (53.10%) |
| Gemma 3 | all_at_once | 69 | 57/115 (49.57%) | 11/113 (9.73%) | 41/113 (36.28%) | 64/113 (56.64%) |
| Gemma 3 | binary_search | 69 | 50/115 (43.48%) | 15/113 (13.27%) | 48/113 (42.48%) | 55/113 (48.67%) |
| Gemma 3 | step_by_step | 69 | 54/115 (46.96%) | 27/113 (23.89%) | 46/113 (40.71%) | 60/113 (53.10%) |
| Qwen+ 1 | all_at_once | 139 | 25/45 (55.56%) | 7/45 (15.56%) | 17/45 (37.78%) | 25/45 (55.56%) |
| Qwen+ 1 | binary_search | 139 | 19/45 (42.22%) | 6/45 (13.33%) | 10/45 (22.22%) | 12/45 (26.67%) |
| Qwen+ 1 | step_by_step | 139 | 18/45 (40.00%) | 8/45 (17.78%) | 17/45 (37.78%) | 18/45 (40.00%) |
| Qwen+ 2 | all_at_once | 143 | 22/41 (53.66%) | 5/41 (12.20%) | 15/41 (36.59%) | 24/41 (58.54%) |
| Qwen+ 2 | binary_search | 143 | 21/41 (51.22%) | 2/41 (4.88%) | 7/41 (17.07%) | 12/41 (29.27%) |
| Qwen+ 2 | step_by_step | 143 | 21/41 (51.22%) | 9/41 (21.95%) | 16/41 (39.02%) | 17/41 (41.46%) |

## 统一量化版

| 轮次 | 策略 | 剔除样本数 | Agent accuracy | Step exact | Step ±1 | Step ±2 |
|---|---|---:|---:|---:|---:|---:|
| DeepSeek 1 | all_at_once | 173 | 5/11 (45.45%) | 4/11 (36.36%) | 8/11 (72.73%) | 9/11 (81.82%) |
| DeepSeek 1 | binary_search | 173 | 5/11 (45.45%) | 2/11 (18.18%) | 6/11 (54.55%) | 6/11 (54.55%) |
| DeepSeek 1 | step_by_step | 173 | 6/11 (54.55%) | 4/11 (36.36%) | 6/11 (54.55%) | 8/11 (72.73%) |
| DeepSeek 2 | all_at_once | 173 | 8/11 (72.73%) | 1/11 (9.09%) | 6/11 (54.55%) | 7/11 (63.64%) |
| DeepSeek 2 | binary_search | 173 | 2/11 (18.18%) | 0/11 (0.00%) | 3/11 (27.27%) | 4/11 (36.36%) |
| DeepSeek 2 | step_by_step | 173 | 6/11 (54.55%) | 4/11 (36.36%) | 7/11 (63.64%) | 8/11 (72.73%) |
| DeepSeek 3 | all_at_once | 173 | 8/11 (72.73%) | 2/11 (18.18%) | 6/11 (54.55%) | 7/11 (63.64%) |
| DeepSeek 3 | binary_search | 173 | 5/11 (45.45%) | 1/11 (9.09%) | 4/11 (36.36%) | 5/11 (45.45%) |
| DeepSeek 3 | step_by_step | 173 | 7/11 (63.64%) | 4/11 (36.36%) | 6/11 (54.55%) | 7/11 (63.64%) |
| Qwen 1 | all_at_once | 173 | 7/11 (63.64%) | 1/11 (9.09%) | 5/11 (45.45%) | 7/11 (63.64%) |
| Qwen 1 | binary_search | 173 | 2/11 (18.18%) | 1/11 (9.09%) | 5/11 (45.45%) | 5/11 (45.45%) |
| Qwen 1 | step_by_step | 173 | 4/11 (36.36%) | 1/11 (9.09%) | 4/11 (36.36%) | 4/11 (36.36%) |
| Qwen 2 | all_at_once | 173 | 7/11 (63.64%) | 1/11 (9.09%) | 5/11 (45.45%) | 7/11 (63.64%) |
| Qwen 2 | binary_search | 173 | 5/11 (45.45%) | 1/11 (9.09%) | 5/11 (45.45%) | 5/11 (45.45%) |
| Qwen 2 | step_by_step | 173 | 4/11 (36.36%) | 1/11 (9.09%) | 4/11 (36.36%) | 5/11 (45.45%) |
| Qwen 3 | all_at_once | 173 | 7/11 (63.64%) | 1/11 (9.09%) | 5/11 (45.45%) | 7/11 (63.64%) |
| Qwen 3 | binary_search | 173 | 5/11 (45.45%) | 1/11 (9.09%) | 5/11 (45.45%) | 5/11 (45.45%) |
| Qwen 3 | step_by_step | 173 | 4/11 (36.36%) | 1/11 (9.09%) | 4/11 (36.36%) | 5/11 (45.45%) |
| Gemma 1 | all_at_once | 173 | 5/11 (45.45%) | 0/11 (0.00%) | 5/11 (45.45%) | 7/11 (63.64%) |
| Gemma 1 | binary_search | 173 | 3/11 (27.27%) | 0/11 (0.00%) | 5/11 (45.45%) | 6/11 (54.55%) |
| Gemma 1 | step_by_step | 173 | 7/11 (63.64%) | 4/11 (36.36%) | 7/11 (63.64%) | 8/11 (72.73%) |
| Gemma 2 | all_at_once | 173 | 5/11 (45.45%) | 0/11 (0.00%) | 5/11 (45.45%) | 7/11 (63.64%) |
| Gemma 2 | binary_search | 173 | 3/11 (27.27%) | 0/11 (0.00%) | 5/11 (45.45%) | 6/11 (54.55%) |
| Gemma 2 | step_by_step | 173 | 7/11 (63.64%) | 4/11 (36.36%) | 7/11 (63.64%) | 8/11 (72.73%) |
| Gemma 3 | all_at_once | 173 | 5/11 (45.45%) | 0/11 (0.00%) | 5/11 (45.45%) | 7/11 (63.64%) |
| Gemma 3 | binary_search | 173 | 3/11 (27.27%) | 0/11 (0.00%) | 5/11 (45.45%) | 6/11 (54.55%) |
| Gemma 3 | step_by_step | 173 | 7/11 (63.64%) | 4/11 (36.36%) | 7/11 (63.64%) | 8/11 (72.73%) |
| Qwen+ 1 | all_at_once | 173 | 7/11 (63.64%) | 3/11 (27.27%) | 7/11 (63.64%) | 8/11 (72.73%) |
| Qwen+ 1 | binary_search | 173 | 6/11 (54.55%) | 2/11 (18.18%) | 3/11 (27.27%) | 4/11 (36.36%) |
| Qwen+ 1 | step_by_step | 173 | 5/11 (45.45%) | 3/11 (27.27%) | 7/11 (63.64%) | 7/11 (63.64%) |
| Qwen+ 2 | all_at_once | 173 | 7/11 (63.64%) | 3/11 (27.27%) | 7/11 (63.64%) | 8/11 (72.73%) |
| Qwen+ 2 | binary_search | 173 | 5/11 (45.45%) | 1/11 (9.09%) | 3/11 (27.27%) | 4/11 (36.36%) |
| Qwen+ 2 | step_by_step | 173 | 5/11 (45.45%) | 3/11 (27.27%) | 8/11 (72.73%) | 8/11 (72.73%) |

## 请求用量与原始文件

筛选评判样本不会退回已发生的请求或费用。以下仍列原运行全部usage，未知usage预留并非实际账单。

| 轮次 | 策略 | 最终状态 | 请求数 | 输入tokens | 输出tokens | 估算CNY | 原始文件 |
|---|---|---|---:|---:|---:|---:|---|
| DeepSeek 1 | all_at_once | ok=184 | 184 | 1,428,382 | 2,693 | 1.439154 | [checkpoint](results/formal_all_at_once.jsonl) · [usage](results/formal_all_at_once.usage.jsonl) · [config](results/formal_all_at_once.config.json) |
| DeepSeek 1 | binary_search | ok=183, error=1 | 840 | 2,974,820 | 5,548 | 2.997012 | [checkpoint](results/formal_binary_search.jsonl) · [usage](results/formal_binary_search.usage.jsonl) · [config](results/formal_binary_search.config.json) |
| DeepSeek 1 | step_by_step | ok=184 | 1156 | 2,919,823 | 13,488 | 2.973775 | [checkpoint](results/formal_step_by_step.jsonl) · [usage](results/formal_step_by_step.usage.jsonl) · [config](results/formal_step_by_step.config.json) |
| DeepSeek 2 | all_at_once | ok=181, error=3 | 185 | 1,450,049 | 42,205 | 1.618869 | [checkpoint](results/deepseek_paper_rerun1/all_at_once.jsonl) · [usage](results/deepseek_paper_rerun1/all_at_once.usage.jsonl) · [config](results/deepseek_paper_rerun1/all_at_once.config.json) |
| DeepSeek 2 | binary_search | ok=184 | 624 | 1,499,102 | 1,248 | 1.504094 | [checkpoint](results/deepseek_paper_rerun1/binary_search.jsonl) · [usage](results/deepseek_paper_rerun1/binary_search.usage.jsonl) · [config](results/deepseek_paper_rerun1/binary_search.config.json) |
| DeepSeek 2 | step_by_step | ok=184 | 1224 | 3,370,650 | 120,016 | 3.850714 | [checkpoint](results/deepseek_paper_rerun1/step_by_step.jsonl) · [usage](results/deepseek_paper_rerun1/step_by_step.usage.jsonl) · [config](results/deepseek_paper_rerun1/step_by_step.config.json) |
| DeepSeek 3 | all_at_once | ok=183, retry_exhausted=1 | 193 | 1,523,967 | 45,671 | 1.706651 | [checkpoint](results/deepseek_paper_run3/all_at_once.jsonl) · [usage](results/deepseek_paper_run3/all_at_once.usage.jsonl) · [config](results/deepseek_paper_run3/all_at_once.config.json) |
| DeepSeek 3 | binary_search | ok=184 | 914 | 2,530,083 | 1,828 | 2.537395 | [checkpoint](results/deepseek_paper_run3/binary_search.jsonl) · [usage](results/deepseek_paper_run3/binary_search.usage.jsonl) · [config](results/deepseek_paper_run3/binary_search.config.json) |
| DeepSeek 3 | step_by_step | ok=144, retry_exhausted=34, error=6 | 2670 | 6,212,098 | 271,629 | 7.298614 | [checkpoint](results/deepseek_run3_step_replacement1/step_by_step.jsonl) · [usage](results/deepseek_run3_step_replacement1/step_by_step.usage.jsonl) · [config](results/deepseek_run3_step_replacement1/step_by_step.config.json) |
| Qwen 1 | all_at_once | ok=169, error=15 | 184 | 1,519,261 | 26,179 | 0.000000 | [checkpoint](results/qwen7b_1m_paper_run1/all_at_once.jsonl) · [usage](results/qwen7b_1m_paper_run1/all_at_once.usage.jsonl) · [config](results/qwen7b_1m_paper_run1/all_at_once.config.json) |
| Qwen 1 | binary_search | ok=184 | 635 | 1,579,700 | 1,905 | 0.000000 | [checkpoint](results/qwen7b_1m_paper_run1/binary_search.jsonl) · [usage](results/qwen7b_1m_paper_run1/binary_search.usage.jsonl) · [config](results/qwen7b_1m_paper_run1/binary_search.config.json) |
| Qwen 1 | step_by_step | ok=184 | 661 | 1,535,437 | 75,773 | 0.000000 | [checkpoint](results/qwen7b_1m_paper_run1/step_by_step.jsonl) · [usage](results/qwen7b_1m_paper_run1/step_by_step.usage.jsonl) · [config](results/qwen7b_1m_paper_run1/step_by_step.config.json) |
| Qwen 2 | all_at_once | ok=170, retry_exhausted=14 | 271 | 2,295,040 | 51,169 | 0.000000 | [checkpoint](results/qwen7b_1m_paper_run2/all_at_once.jsonl) · [usage](results/qwen7b_1m_paper_run2/all_at_once.usage.jsonl) · [config](results/qwen7b_1m_paper_run2/all_at_once.config.json) |
| Qwen 2 | binary_search | ok=178, retry_exhausted=6 | 881 | 2,299,794 | 2,643 | 0.000000 | [checkpoint](results/qwen7b_1m_paper_run2/binary_search.jsonl) · [usage](results/qwen7b_1m_paper_run2/binary_search.usage.jsonl) · [config](results/qwen7b_1m_paper_run2/binary_search.config.json) |
| Qwen 2 | step_by_step | ok=177, retry_exhausted=7 | 794 | 1,648,737 | 131,247 | 0.000000 | [checkpoint](results/qwen7b_1m_paper_run2/step_by_step.jsonl) · [usage](results/qwen7b_1m_paper_run2/step_by_step.usage.jsonl) · [config](results/qwen7b_1m_paper_run2/step_by_step.config.json) |
| Qwen 3 | all_at_once | ok=170, retry_exhausted=14 | 271 | 2,295,040 | 51,169 | 0.000000 | [checkpoint](results/qwen7b_1m_paper_run3/all_at_once.jsonl) · [usage](results/qwen7b_1m_paper_run3/all_at_once.usage.jsonl) · [config](results/qwen7b_1m_paper_run3/all_at_once.config.json) |
| Qwen 3 | binary_search | ok=176, retry_exhausted=6, error=2 | 874 | 2,294,056 | 10,808 | 0.000000 | [checkpoint](results/qwen7b_1m_paper_run3/binary_search.jsonl) · [usage](results/qwen7b_1m_paper_run3/binary_search.usage.jsonl) · [config](results/qwen7b_1m_paper_run3/binary_search.config.json) |
| Qwen 3 | step_by_step | ok=177, retry_exhausted=7 | 779 | 1,636,501 | 89,720 | 0.000000 | [checkpoint](results/qwen7b_1m_paper_run3/step_by_step.jsonl) · [usage](results/qwen7b_1m_paper_run3/step_by_step.usage.jsonl) · [config](results/qwen7b_1m_paper_run3/step_by_step.config.json) |
| Gemma 1 | all_at_once | retry_exhausted=24, ok=160 | 477 | 5,409,615 | 67,602 | 0.000000 | [checkpoint](results/gemma3_4b_paper_run1/all_at_once.jsonl) · [usage](results/gemma3_4b_paper_run1/all_at_once.usage.jsonl) · [config](results/gemma3_4b_paper_run1/all_at_once.config.json) |
| Gemma 1 | binary_search | ok=171, retry_exhausted=13 | 1232 | 4,604,396 | 3,723 | 0.000000 | [checkpoint](results/gemma3_4b_paper_run1/binary_search.jsonl) · [usage](results/gemma3_4b_paper_run1/binary_search.usage.jsonl) · [config](results/gemma3_4b_paper_run1/binary_search.config.json) |
| Gemma 1 | step_by_step | ok=136, retry_exhausted=48 | 931 | 834,732 | 54,897 | 0.000000 | [checkpoint](results/gemma3_4b_paper_run1/step_by_step.jsonl) · [usage](results/gemma3_4b_paper_run1/step_by_step.usage.jsonl) · [config](results/gemma3_4b_paper_run1/step_by_step.config.json) |
| Gemma 2 | all_at_once | retry_exhausted=24, ok=160 | 477 | 5,409,615 | 67,602 | 0.000000 | [checkpoint](results/gemma3_4b_paper_run2/all_at_once.jsonl) · [usage](results/gemma3_4b_paper_run2/all_at_once.usage.jsonl) · [config](results/gemma3_4b_paper_run2/all_at_once.config.json) |
| Gemma 2 | binary_search | ok=171, retry_exhausted=13 | 1232 | 4,604,396 | 3,723 | 0.000000 | [checkpoint](results/gemma3_4b_paper_run2/binary_search.jsonl) · [usage](results/gemma3_4b_paper_run2/binary_search.usage.jsonl) · [config](results/gemma3_4b_paper_run2/binary_search.config.json) |
| Gemma 2 | step_by_step | ok=136, retry_exhausted=48 | 931 | 834,732 | 54,897 | 0.000000 | [checkpoint](results/gemma3_4b_paper_run2/step_by_step.jsonl) · [usage](results/gemma3_4b_paper_run2/step_by_step.usage.jsonl) · [config](results/gemma3_4b_paper_run2/step_by_step.config.json) |
| Gemma 3 | all_at_once | retry_exhausted=24, ok=160 | 477 | 5,409,615 | 67,602 | 0.000000 | [checkpoint](results/gemma3_4b_paper_run3/all_at_once.jsonl) · [usage](results/gemma3_4b_paper_run3/all_at_once.usage.jsonl) · [config](results/gemma3_4b_paper_run3/all_at_once.config.json) |
| Gemma 3 | binary_search | ok=171, retry_exhausted=13 | 1232 | 4,604,396 | 3,723 | 0.000000 | [checkpoint](results/gemma3_4b_paper_run3/binary_search.jsonl) · [usage](results/gemma3_4b_paper_run3/binary_search.usage.jsonl) · [config](results/gemma3_4b_paper_run3/binary_search.config.json) |
| Gemma 3 | step_by_step | ok=136, retry_exhausted=48 | 931 | 834,732 | 54,897 | 0.000000 | [checkpoint](results/gemma3_4b_paper_run3/step_by_step.jsonl) · [usage](results/gemma3_4b_paper_run3/step_by_step.usage.jsonl) · [config](results/gemma3_4b_paper_run3/step_by_step.config.json) |
| Qwen+ 1 | all_at_once | ok=182, retry_exhausted=2 | 199 | 1,667,164 | 83,829 | 4.004960 | [checkpoint](results/qwen37_plus_paper_run1/all_at_once.jsonl) · [usage](results/qwen37_plus_paper_run1/all_at_once.usage.jsonl) · [config](results/qwen37_plus_paper_run1/all_at_once.config.json) |
| Qwen+ 1 | binary_search | ok=173, retry_exhausted=11 | 1079 | 2,749,020 | 2,158 | 5.515304 | [checkpoint](results/qwen37_plus_paper_run1/binary_search.jsonl) · [usage](results/qwen37_plus_paper_run1/binary_search.usage.jsonl) · [config](results/qwen37_plus_paper_run1/binary_search.config.json) |
| Qwen+ 1 | step_by_step | retry_exhausted=137, ok=47 | 1508 | 1,948,250 | 148,906 | 5.087748 | [checkpoint](results/qwen37_plus_step_rerun1/step_by_step.jsonl) · [usage](results/qwen37_plus_step_rerun1/step_by_step.usage.jsonl) · [config](results/qwen37_plus_step_rerun1/step_by_step.config.json) |
| Qwen+ 2 | all_at_once | ok=181, retry_exhausted=3 | 206 | 1,720,825 | 104,208 | 4.275314 | [checkpoint](results/qwen37_plus_paper_run2/all_at_once.jsonl) · [usage](results/qwen37_plus_paper_run2/all_at_once.usage.jsonl) · [config](results/qwen37_plus_paper_run2/all_at_once.config.json) |
| Qwen+ 2 | binary_search | ok=170, retry_exhausted=14 | 1154 | 2,985,636 | 2,308 | 5.989736 | [checkpoint](results/qwen37_plus_paper_run2/binary_search.jsonl) · [usage](results/qwen37_plus_paper_run2/binary_search.usage.jsonl) · [config](results/qwen37_plus_paper_run2/binary_search.config.json) |
| Qwen+ 2 | step_by_step | retry_exhausted=138, ok=46 | 1562 | 2,189,839 | 149,163 | 5.572982 | [checkpoint](results/qwen37_plus_run2_step_replacement1/step_by_step.jsonl) · [usage](results/qwen37_plus_run2_step_replacement1/step_by_step.usage.jsonl) · [config](results/qwen37_plus_run2_step_replacement1/step_by_step.config.json) |

## 协议与替换记录

DeepSeek模型deepseek-flash；Qwen为myaniu/qwen2.5-1m:7b-instruct-q4_K_M；Gemma为gemma3:4b。Gemma三轮数据使用原始checkpoint重新评分，纠正早期报告all-at-once Step ±2的抄录错误：83/181（45.86%）。

DeepSeek第三轮step-by-step采用deepseek_run3_step_replacement1；原含112条请求错误的旧结果按用户要求弃用，不进入27组失败并集，旧费用与记录仍保留审计。替换重跑有6次transport error，未知用量按预留记账。

DeepSeek第一次是历史custom JSON，prompt provenance不完整；第二次binary search有step-0退化。当前binary区间语义仍待审计。Qwen第一次与后两轮最终校验及修正规则不同。Gemma单条smoke输出格式未通过；全量包含六次修正。Qwen+第二轮旧step-by-step有96个HTTP 400 invalid_parameter_error；替换被接受前仍使用旧结果，替换被接受后该数字仅描述被弃用的历史运行。不能将请求失败简单解释为模型回答错误；失败按端到端主分母计错，但需在解读中单列。诊断请求计入所属运行的provider用量，不计新增样本。温度0的独立重复运行不能当作不同随机种子的统计独立证据。

| 轮次 | 协议 |
|---|---|
| DeepSeek 1 | 历史custom JSON |
| DeepSeek 2 | Appendix G；无六次修正 |
| DeepSeek 3 | Appendix G；六次修正；step使用替换重跑 |
| Qwen 1 | Appendix G；无六次修正 |
| Qwen 2 | Appendix G；六次修正 |
| Qwen 3 | Appendix G；六次修正 |
| Gemma 1 | Appendix G；六次修正 |
| Gemma 2 | Appendix G；六次修正 |
| Gemma 3 | Appendix G；六次修正 |
| Qwen+ 1 | Appendix G；Qwen3.7-plus；显式关闭思考；六次修正；step使用独立替换run |
| Qwen+ 2 | Appendix G；Qwen3.7-plus；显式关闭思考；六次修正；step按有效替换标记选择 |

Qwen+1的step采用qwen37_plus_step_rerun1，旧含129条传输错误的step不参与评分或失败并集。Qwen+2 step现采用qwen37_plus_run2_step_replacement1完整覆盖替换，旧第二轮step仅作历史审计，不参与当前评分或失败并集。替换结果46/184成功、138/184 retry_exhausted；该历史HTTP 400归因仍未确定。替换run的usage单独列示；已弃用运行的历史用量和费用不与之合并，也不会因替换而退回。

机器可读四版指标、逐组失败集合和每版剔除样本列表见 [failure_attribution_versions.json](results/failure_attribution_versions.json)。

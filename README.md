# ap-physicalai-2 — Практика №2: обучение PandaPickCube

Обучение политики для задачи **PandaPickCube** в MuJoCo Playground с использованием PPO (RSL-RL).  
Цель практики — зафиксировать baseline, провести контролируемые эксперименты с параметрами обучения и награды, сравнить метрики **mean_reward** и **success rate (SR)** и объяснить расхождения между ними.

---

## Содержание

- [Параметры обучения](#параметры-обучения)
- [Метрики](#метрики)
- [Результаты экспериментов](#результаты-экспериментов)
- [Воспроизведение](#воспроизведение)
- [Выводы](#выводы)

---

## Параметры обучения

| Параметр | Где искать | Ключ / флаг | По умолчанию |
|---|---|---|---|
| `num_envs` | `train.py` | `--num_envs` | `4096` (CUDA) / `64` (CPU) |
| `learning_rate` | `manipulation_params.rsl_rl_config("PandaPickCube")` | `cfg_dict['algorithm']['learning_rate']` | `0.001` |
| `max_iters` | `train.py` | `--max_iters` | `1001` |
| `gripper_box` | `env_cfg.reward_config.scales` | `gripper_box` | `4.0` |

---

## Метрики

| Метрика | Что измеряет | Где смотреть |
|---|---|---|
| **mean_reward** | Средняя награда на последней итерации обучения — метрика оптимизации PPO | Последняя строка вывода `train.py` / TensorBoard |
| **SR (success rate)** | Доля успешных эпизодов из 10 на инференсе; успех = куб в пределах `0.05 м` от цели | Итог `inference.py --episodes 10` |

> ⚠️ `mean_reward` зависит от заданной функции награды, поэтому **между разными reward-конфигурациями его нельзя сравнивать напрямую**.  
> `SR` — независимая метрика выполнения задачи, пригодная для прямого сравнения любых запусков.

---

## Результаты экспериментов

| Эксперимент | Изменение | mean_reward | Δ mean_reward | SR | Δ SR | Время | Поведение |
|---|---|---:|---:|---:|---:|---:|---|
| `baseline` | — | 1388.55 | — | 9/10 | — | 118.9 мин | Рука дотягивается до куба, поднимает, несёт к цели; на видео все 3 эпизода успешны |
| `num_envs_2048` | `--num_envs 2048` | 1310.80 | −77.75 (−5.6%) | 10/10 | +1/10 | 38.6 мин | Движения уверенные, доставляет куб к цели; на видео все эпизоды успешны |
| `box_target_strong` | `box_target = 40.0` | 1059.90 | −328.65 (−23.7%) | 0/10 | −9/10 | 64.1 мин | Рука доходит до куба, но не смыкает гриппер. Захвата нет, куб остаётся на месте |
| `qpos_strong` | `robot_target_qpos = 30.0` | 4530.38 | +3141.83 (+226.3%) | 0/10 | −9/10 | 82.5 мин | Робот стоит неподвижно, не пытается взять куб |
| `gripper_box_zero` | `gripper_box = 0.0` | 82.16 | −1306.39 (−94.1%) | 0/10 | −9/10 | 76.4 мин | Робот стоит неподвижно, не подходит к кубу |

---

## Воспроизведение

### Изменение `num_envs`

```bash
python3 train.py --num_envs 2048 --exp_name num_envs_2048
python3 inference.py --checkpoint logs/num_envs_2048/model_<последний>.pt --episodes 10
```

### Изменение весов награды

Перед вызовом `registry.load(...)` в `train.py` добавьте строку:

```python
# box_target_strong
env_cfg.reward_config.scales.box_target = 40.0

# qpos_strong
env_cfg.reward_config.scales.robot_target_qpos = 30.0

# gripper_box_zero
env_cfg.reward_config.scales.gripper_box = 0.0
```

Затем:

```bash
python3 train.py --exp_name box_target_strong
python3 inference.py --checkpoint logs/box_target_strong/model_<последний>.pt --episodes 10

python3 train.py --exp_name qpos_strong
python3 inference.py --checkpoint logs/qpos_strong/model_<последний>.pt --episodes 10

python3 train.py --exp_name gripper_box_zero
python3 inference.py --checkpoint logs/gripper_box_zero/model_<последний>.pt --episodes 10
```

`model_<последний>.pt` — чекпоинт с наибольшим номером итерации в папке `logs/<exp_name>/`.

---

## Выводы

1. **Baseline** — рабочая точка отсчёта: `mean_reward = 1388.55`, `SR = 9/10`, время обучения 118.9 мин.
2. **`num_envs = 2048`** сократил время обучения в ~3 раза (118.9 → 38.6 мин) при `SR = 10/10`. Разумный компромисс, когда важна скорость итераций; `mean_reward` немного ниже baseline, но в пределах разумного.
3. **`box_target = 40.0`** не дал ожидаемого улучшения: `mean_reward` снизился, `SR = 0/10`, агент не смыкает гриппер. Усиление основной компоненты награды само по себе не гарантирует успех — возможен локальный оптимум и дисбаланс между компонентами.
4. **`robot_target_qpos = 30.0`** — пример **reward hacking**: `mean_reward` очень высокий (4530.38), но `SR = 0/10`. Агент максимизировал вспомогательную компоненту «стоять в стартовой позе» и не решал задачу PickCube.
5. **`gripper_box = 0.0`** подтверждает важность компоненты приближения: без неё агент не подходит к кубу, `SR = 0/10`, `mean_reward` падает до 82.16.

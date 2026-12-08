# Zawodny, Boyd & Burley (2016): DJI 9443, 5400 об/хв

N. S. Zawodny, D. D. Boyd Jr., C. L. Burley, *Acoustic Characterization and Prediction of
Representative, Small-Scale Rotary-Wing Unmanned Aircraft System Components*, AHS 72nd Forum, 2016.

Оцифровані дані взято з бази FLOWUnsteady (`database/data/`, ліцензія MIT). Мікрофони на 1.905 м
від центру ротора, кут від площини обертання: «−» — під гвинтом (у потоці), «+» — над ним.
Повітря: ρ = 1.071778 кг/м³, μ = 1.85508e-5 Па·с, c = 342.35 м/с.

| Файл | Що | Стовпці |
|---|---|---|
| `zawodny_fig14_topright_exp00.csv` | Рівень BPF1 (180 Гц) від кута | дБ, кут° |
| `zawodny_fig14_bottomright_exp00.csv` | Рівень BPF2 від кута | дБ, кут° |
| `zawodny_fig12_left_5400_00.csv` | OASPL від кута | дБ, кут° |
| `zawodny_fig12_right_5400_00.csv` | OASPL(A) від кута | дБ(A), кут° |
| `zawodny_dji9443-fig9-OTO-5400.csv` | 1/3-октавний спектр при −45° | Гц, дБ |
| `zawodny_dji9443_spl_5400_01.csv` | Вузькосмуговий спектр при −45° | Гц, дБ |

`../database/` — геометрія DJI 9443 у форматі FLOWUnsteady (rotors/, airfoils/) з того ж репозиторію.

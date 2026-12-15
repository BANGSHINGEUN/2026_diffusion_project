# CFG 시각화 프로젝트 인수인계

GitHub Pages는 `main`의 정적 사이트를 배포합니다. 제출용 README에는 수학적 배경, 시뮬레이터 사용법, 구현과 관찰 결과를 정리했습니다. [배포 사이트](https://bangshingeun.github.io/2026_diffusion_project/how-cfg-shapes-sample-diversity/) · [소스 저장소](https://github.com/BANGSHINGEUN/2026_diffusion_project) · [README](README.md) · [재현 안내](docs/technical-notes.md#reproduce-the-data-and-checks) · [출처](NOTICE.md)

## 프로젝트가 보여 주려는 것

Sampling에서 두 가지 질문을 다룹니다. 시간 `t`가 줄어들 때 CFG score가 입자의 궤적을 어떻게 바꾸는지 살펴보고, 같은 시작점에서 조건과 강도 `w`를 바꿨을 때 도착점이 몇 개의 가지에 분포하는지 비교합니다.

- Autoguidance 논문 Figure 1은 두 클래스의 가지 모양 분포와 샘플의 품질·다양성 변화를 비교합니다. Figure 2는 중간 노이즈에서 학습된 conditional 및 unconditional density, 밀도 비율의 기울기, 그리고 그 score를 따라가는 궤적을 확대해 비교합니다. 이 프로젝트는 같은 NVIDIA EDM2 toy GMM의 분석적 score를 사용합니다. [논문](https://arxiv.org/abs/2406.02507)
- 원래 요청은 `CFG_Visualization_Project_Spec_v2.md`를 바탕으로 Sampling, Distributions, Fokker–Planck Consistency를 구현하는 것이었습니다. 이후 대화에서 **가지 다양성이 줄어드는 과정을 보여 주는 것**을 강조했고, Diversity 실험이 추가됐습니다.
- 원본 명세와 `lec06-guidance (1).pdf`, `project-announcement (3).pdf`, `Guiding a Diffusion Model with a Bad Version of Itself.pdf`는 채팅 첨부 자료였습니다. 로컬에서 원문이 필요하면 원본 파일을 참고하세요. 구현의 최신 UI 결정은 아래에 정리했습니다.

## 현재 구현

### Sampling

- **Tree condition**은 A+B 전체, A 전체, A 서브트리, A 단일 경로, 굵은 뿌리, 가는 줄기, 중심선, 가장자리의 여덟 가지입니다.
- 서브트리는 A의 공통 뿌리 선분과 첫 왼쪽 분기 아래의 모든 자손(64개 선분, 32개 끝가지)을 포함합니다. 단일 경로는 뿌리에서 직선거리가 가장 먼 말단 LRLRLL까지 이어지는 일곱 선분입니다.
- 두께와 중심선·가장자리 조건은 모두 A+B에 적용합니다. 가지에 수직인 표준편차가 0.010 이상인 선분은 14개, 미만은 240개입니다. 각 생성 선분의 중심선에서 0.67449 표준편차 이내와 그 바깥은 각각 전체 혼합분포 질량의 50%입니다.
- 조건부 밀도 보기는 모든 조건에 Tree A와 같은 반투명 살구색 세 단계와 얇은 밀도 윤곽선을 사용합니다. 바깥에서 안쪽으로 조건부 질량의 95%, 80%, 50%입니다.
- 굵은 뿌리·가는 줄기는 가장 옅은 색에 각 선택 선분의 원래 가우시안 8개로 구한 개별 95% 밀도 영역도 합쳐, 확률 질량이 작은 말단까지 폭 전체가 보입니다.
- 서브트리와 단일 경로는 현재 유효 노이즈 `√(t + σ_target²)`의 조건부 밀도를 그립니다. 확률 질량이 작은 말단은 95% 윤곽 밖에 있을 수 있습니다. 조건 카드는 선택한 목표 노이즈에서 마지막 샘플링 프레임(t = 0)의 밀도 레이어를 같은 색으로 그립니다.
- 중심선과 가장자리의 기본 채색은 **Branch regions at current noise**입니다. 가장 옅은 채움은 현재 시점에서 두 조건의 95% 밀도 영역을 합친 면이고, 안쪽 두 단계는 각 조건의 80%, 50% 등고선을 따릅니다. 각 선분의 중심 띠 반폭은 `0.67449 × √(width² + t + σ_target²)`이며 갈림길에서 띠를 합칩니다. 바깥쪽은 띠의 여집합입니다. 선택한 쪽은 살구색, 반대쪽은 회색이고 점선은 현재 선택 조건의 95% 윤곽입니다. 샘플링 모델은 원래의 깨끗한 가지 단면에 정의한 조건을 사용합니다.
- Sampling 그래프의 **Endpoint diversity**는 1,200개 도착점을 두 트리의 공통 14개 그룹에 배정해 유효 그룹 수를 표시합니다. 선택한 조건과 목표 노이즈에서 가장 가까운 실측 강도를 `w = 1`과 비교합니다.
- 가운데 큰 캔버스 하나에서 트리 조건과 슬라이더로 강도 `0 ≤ w ≤ 16`을 고릅니다. 간격은 0.001입니다. `w = 0`은 Unconditional, `w = 0.5`는 두 score의 중간값, `w = 1`은 Conditional, `w > 1`은 CFG extrapolation입니다. 기본값은 Tree A 전체, `w = 8`, 중간 노이즈 `σ ≈ 0.12`, Density region, CFG 화살표만 켜진 상태입니다.
- `Reset`은 좌표별 표준편차 1인 공통 Gaussian 시작을 보여 줍니다. 처음 세로 좌표 범위는 `[-1.5, 1.5]`이고, 가로 범위는 동일한 축척으로 화면 비율에 맞춥니다. `Play`와 시간 슬라이더는 65개 저장 시점 사이에서 입자 좌표를 보간하며, 전체 재생은 5.12초입니다. `Final`은 `t = 0`입니다. 같은 입자 번호는 다른 `w`에서도 같은 초기 노이즈 표본을 가리킵니다. 기본은 수동 줌입니다. 플롯에서 휠을 위아래로 돌리면 커서 아래 좌표를 고정한 채 0.5배에서 12배 사이로 확대·축소합니다. Auto zoom을 켜면 재생 진행률에 따라 1배에서 12배까지 부드럽게 확대합니다. 선택한 입자 또는 조사 좌표를 따라가며 휠 줌·드래그와 가지 비교 보기에서는 지정한 화면 범위를 사용합니다.
- **All trajectories**는 기본으로 켜져 있으며, 현재 강도에서 1,200개 입자 각각의 초기 위치부터 현재 프레임까지 저장된 궤적을 옅은 선으로 그립니다. 네 색은 A+B 전체 기준(σ_target = 0.01)에서 두 나무의 첫 분기로 정하며, 공통 줄기의 입자는 같은 나무의 가지에 도착한 입자 중 초기 위치가 가장 가까운 입자의 색을 따릅니다. 조건과 강도, 목표 노이즈를 바꿔도 색은 유지됩니다. `Fit view`는 현재 샘플링 시점에서 원점을 화면 가운데에 놓고 세로 범위를 −1.5~1.5로 맞춥니다. 클릭한 좌표에 세 벡터를 고정하고, 좌우 방향키로 입자를 바꾸거나 드래그로 같은 배율에서 화면을 이동할 수 있습니다.
- **Final → Play w**를 누르면 같은 확산 시간에서 1,200개 입자의 경로가 현재 강도부터 16까지 연속적으로 바뀝니다. Tree A는 강도 129개, 세부 조건 여섯 개는 강도 41개를 적분하며 중간 강도는 매 화면 갱신마다 입자 위치를 보간합니다. 전체 트리 조건에서는 모든 강도의 궤적이 같습니다. 점과 궤적의 색은 각 입자의 `w=1` 도착 가지를 따라갑니다. 가지가 갈라지는 경계에서는 보간한 경로가 두 가지 사이에 나타날 수 있습니다. 유효 가지 수와 전이표에는 실제 집계한 가장 가까운 강도를 명시합니다.
- **Full grid**와 **Density region** 모두에서 클릭한 좌표에 세 score를 표시합니다. 범례를 닫거나 강도와 시간을 바꿔도 같은 좌표에 고정됩니다. 두 보기 모두 고정점의 화살표 끝은 `p + 0.004 × score(p)`입니다. Density region의 밀도 필터와 가변 배율은 배경 격자에 적용합니다. 그래프에 포커스를 두고 Enter로 점의 score 범례를 열거나 Esc로 닫을 수 있습니다.
- **Sampling time과 Target noise는 별개입니다.** 분산 시간은 `t = σ²`이고, 목표 분포의 추가 표준편차는 `σ_target ∈ {0.01, 0.02, 0.04, 0.08, 0.16, 0.32}`입니다. 시간에 따른 밀도와 score는 `σ_eff = sqrt(t + σ_target²)`를 기준으로 합니다. 목표 밀도 윤곽은 현재 시점의 조건부 밀도로, 넓은 분포에서 가지 모양으로 변합니다. 중간 노이즈의 윤곽은 저장된 격자에서 보간하고, 종점은 선택한 Target noise의 격자를 씁니다.
- **최신 score 표기는 교재의 extrapolation 도식**입니다. 수식 카드 세 개로 Unconditional `s_u`, Conditional `s_c`, CFG `w s_c + (1 − w) s_u`를 켜고 끕니다. 세 score를 비교할 때 화살표는 같은 좌표에서 출발합니다. 세 score를 켜면 표시되는 각 점에서 화살표 끝점 사이에 점선을 그립니다. 선택점의 점선은 진하게 표시합니다. `w > 1`이면 CFG 끝점이 Conditional 끝점 너머로 이동합니다. 별도 Guidance 카드와 파란 Guidance 벡터는 마지막 사용자 요청에 따라 제거했습니다. `G = s_c − s_u`는 수치 계산과 Consistency에서 계속 사용합니다.
- **Full grid**는 score 1단위를 그래프 좌표 0.004단위로 그립니다. 같은 점과 score에서 끝점은 항상 `p + 0.004 × score(p)`이며, 화면에서는 분포와 같은 배율로 확대됩니다. 격자점은 데이터 원점에 정렬되며, 확대하면 기존 점 사이의 화면 간격이 벌어집니다. 1.5배, 3배, 6배, 12배에 도달할 때마다 기존 격자 사이를 반으로 나누고 새 좌표의 score를 직접 계산합니다. 축소할 때는 같은 단계를 역순으로 따릅니다. 전체 벡터 중 최댓값에 맞추는 정규화는 시간이나 `w`를 바꿀 때 길이 비교를 어렵게 해 제거했습니다. 끝점이 화면 밖에 있으면 보이는 선분만 그립니다. **Density region**은 저장 프레임 세 칸 전의 목표 클래스 95% 최고밀도 영역에서 격자점을 고릅니다. 시작 구간에서는 첫 프레임을 사용하며 score와 밀도 윤곽은 현재 시점을 따릅니다. 1배 이하의 격자 간격은 노이즈를 따르고, 1배에서 2배 사이에서는 Full grid 간격으로 부드럽게 전환합니다. 3·6·12배에 가까워지면 밀도 영역 안의 기존 격자점 사이에 새 화살표가 서서히 나타납니다. 축소하면 그 과정이 역순으로 진행됩니다. 분산 시간 `t < 0.00124`에서 4배를 넘겨 확대하면 현재 밀도가 높은 가지 안쪽을 우선합니다. 종점의 12배 화면에서는 현재 80% 질량 윤곽 안에서 격자점을 고릅니다. 가까운 점에서 방향이 비슷한 벡터는 간격을 두고 표시하고, 안쪽 등고선을 가로지르는 화살표와 점선도 검사합니다. 기본 길이 상한은 기준 격자 간격의 2.4배이고, 후반부 확대 화면에서는 표시 길이 상한도 점진적으로 낮춰 종점의 12배에서 노이즈로 정한 간격의 네 배 이내로 제한합니다. Density region의 배율은 노이즈와 줌으로 정하고 캡션에 표시합니다. 모든 격자점과 w에서 같은 선형 배율을 씁니다. 각 flow는 독립적으로 길이 상한, 윤곽, 후반 확대 시의 간격 조건을 적용합니다. 세 화살표가 보이는 점에서는 끝점을 잇는 점선의 각 구간도 윤곽을 확인한 뒤 표시합니다. 선택점의 세 벡터는 확대 도식에서도 볼 수 있습니다. 확대 도식은 세 끝점이 들어오도록 배율을 맞추고 아래에 눈금 막대를 표시합니다. 선택점에서는 생략된 score의 실제 크기도 읽을 수 있습니다. 입자 밀도 박스와 단위 길이 화살표는 탐색 중 검토한 이전 방식입니다.

## 해석할 때 중요한 구분

- 두 갈림길 그림은 같은 시점에 조건부 밀도와 주황색 가지 출신일 사후확률을 비교합니다. 조건부 밀도는 공통 갈림길에서 더 높고(3.89 대 2.69), 주황색 출신일 확률은 그다음 갈림길에서 더 높습니다(97.6% 대 74.4%). 그 아래 세 패널은 같은 1,200개 점을 끝까지 적분한 결과입니다. [갈림길 비교](https://bangshingeun.github.io/2026_diffusion_project/how-cfg-shapes-sample-diversity/#fork-comparison) · [도착점 비교](https://bangshingeun.github.io/2026_diffusion_project/how-cfg-shapes-sample-diversity/#subtree-endpoints)
- 이 사이트의 궤적과 화살표는 두 클래스, 2,032개 성분의 원본 계열 GMM에서 계산한 궤적과 score이며 중간 강도의 궤적은 인접한 적분 결과로 보간합니다. Sampling은 `N(0, I)`에서 출발하는 비교 실험입니다. 이 시작을 사용한 `w=1`은 conditional **score**를 따라가며, 목표 분포의 정확한 복원에는 해당 시점의 noisy conditional 초기 분포가 필요합니다.
- 고정 시점의 CFG score는 정규화한 `p_c^w p_u^(1−w)`의 score입니다. 시간별 tilt가 Gaussian heat diffusion의 Fokker–Planck 식을 만족하는지는 별도 검증 대상이고, 이것이 Distributions와 Consistency의 연결점입니다.
- 화살표는 해당 위치의 score입니다. 역방향에서는 분산 시간 `t`가 감소하고 PF-ODE가 `dx/dt = −s/2`이므로 입자의 진행 방향은 score와 같은 쪽입니다. 각 강도의 궤적은 매 스텝 score를 다시 계산해 적분한 결과입니다.
- 웹에서 사용하는 score는 Gaussian mixture로 계산합니다. 공식 conditional 및 unconditional checkpoint로 궤적을 생성하는 별도 실험은 [기술 문서](docs/technical-notes.md#try-the-pretrained-toy-models)에 있습니다.

## 로컬 실행과 코드 위치

저장소 루트에서 서버를 띄우고 브라우저로 접속합니다. 커밋된 `data/`와 `vendor/`로 화면을 볼 수 있습니다. [로컬 사이트](http://localhost:3000/)

```sh
git pull --ff-only origin main
python3 -m http.server 3000
```

| 위치 | 수정할 내용 |
| --- | --- |
| [index.html](how-cfg-shapes-sample-diversity/index.html), [style.css](style.css) | 화면 구조, 수식 카드, 컨트롤, 반응형 스타일 |
| [scripts/subtree-endpoints.mjs](scripts/subtree-endpoints.mjs), [scripts/fork-comparison.mjs](scripts/fork-comparison.mjs) | 저장된 데이터에서 갈림길 지도, 두 위치의 수치 비교, 세 강도의 도착점 그림과 지표 재생성 |
| [js/app.js](js/app.js) | `loadSampling`, `renderSampling`, `drawSamplingScores`, `samplingDensity`, `connectSamplingPointer`로 샘플링 UI와 데이터 연결 |
| [js/plots.js](js/plots.js), [js/math.js](js/math.js) | `fieldGrid`, `samplingDensityAt`, `densityFieldMask`, `arrow` 및 분석적 score |
| [js/diversity.js](js/diversity.js), [python/diversity.py](python/diversity.py) | 이전 가지 비교 UI 소스와 가지별 endpoint 통계 |
| [python/engine.py](python/engine.py), [python/kernel.cpp](python/kernel.cpp), [python/analysis.py](python/analysis.py) | GMM 평가, CPU Heun 적분, 밀도 비교와 잔차 계산 |
| [python/precompute.py](python/precompute.py), [python/target_noise.py](python/target_noise.py), [python/conditions.py](python/conditions.py), [python/spatial_conditions.py](python/spatial_conditions.py), [data/manifest.json](data/manifest.json) | 기본 프로필과 Target noise 프리셋 생산. 밀도는 Float32, 강도별 궤적은 차분 압축한 Int16과 복원 배율을 사용 |

별도 터미널에서 검증을 실행합니다. 브라우저 스모크 테스트의 Python 대조와 `validate.py`는 Linux/OpenMP 네이티브 커널을 사용합니다. Chromium 실행 파일을 따로 지정하려면 smoke test에 `--chromium <path>`를 추가할 수 있습니다. [재현 안내](README.md#reproduce-the-data-and-checks)

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt playwright==1.62.0
python -m playwright install chromium
python tests/browser_smoke.py --url http://127.0.0.1:3000/
python python/validate.py --quick
```

인수인계 시점에 Chromium 데스크톱·모바일 스모크 테스트와 수치 검증을 실행해 통과했습니다. 수치 검증은 462개 진단 프레임, 기존 A/B의 1,548개 강도별 적분 결과와 가지 전이 통계를 확인했습니다. 추가된 조건에 대해서는 여섯 목표 σ에서 조건 소속과 사전확률, score, 밀도 윤곽, 표본 궤적, 도착 반경, 전체 트리와 w=0의 불변성을 검증했습니다.

화면을 빠르게 확인하려면 Sampling에서 **세 score 카드 → Example point → w = 2** 순서로 조작해 교재의 외삽 도식을 확인하세요. 다음으로 **Density region → Final**을 선택해 가지 주변의 격자를 보고, `Target noise`의 0.01과 0.32를 비교하면 시각화 동작을 한 번에 점검할 수 있습니다.

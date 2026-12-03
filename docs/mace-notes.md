# MACE 実装メモ

`src/ml/mace/`（cargo feature `mace`）で MACE を libtorch の上で動かす。そのための準備、ファイル形式、注意点をまとめる。
2026-12-03 時点。

## 構成

| 部分 | 中身 |
|---|---|
| `src/ml/neighbor.rs` | 近傍リスト（pure Rust、feature の外）。MACE と同じ向きの有向エッジ `sender -> receiver` を返し、周期境界にも対応する |
| `src/ml/mace/mod.rs` | `MaceModel`（読み込んだモデル。`Arc` で共有する）、`MaceBuilder`（`ForceFieldBuilder`）、単位の換算 |
| `src/ml/mace/torchscript.rs` | TorchScript backend（tch の `CModule`） |
| `src/ml/mace/contrib.rs` | `MaceContrib`。系全体を 1 つの不透明な `Contrib` として扱う |
| `tools/mace/` | uv のプロジェクト。export スクリプトと参照値の生成スクリプトを置く |
| `third_party/torch-sys/` | torch-sys 0.27.0 に MSVC 用の修正を入れたもの（`PATCHED.md`） |

- `MaceBuilder::build` は `ContribForceField` を返す。中身は `MaceContrib` 1 個と、指定された拘束だけ。
- そのため、拘束、`WithCustomTerms`、`FastBuilder`（`Segment::Opaque` として扱われる）、`calc::{energy, optimize, conformer, scan}` がそのまま使える。
- assembly search（`SoftCoreInner`）には対応していない。

## ライセンス

| もの | ライセンス | 扱い |
|---|---|---|
| tch / torch-sys | MIT OR Apache-2.0 | 依存クレート。`third_party/torch-sys` に `LICENSE-MIT` と `LICENSE-APACHE` を置いている |
| libtorch | PyTorch（BSD 系） | 同梱しない |
| mace-torch、e3nn | MIT | `tools/mace` の Python から import するだけ。Rust 側には移植していない |
| MACE-OFF23/24 の重み | Academic Software License（商用不可） | リポジトリに入れない（`models/` は `.gitignore` 済み）。変換したファイルも入れない |

- `tests/data/mace/*.json` に入っているのは座標と計算した数値（エネルギーと力）だけで、重みは入っていない。
- クレートは BSD-3-Clause のまま。

## 準備（Windows で確認済み）

```sh
# 1. Python 環境（torch 2.15.0 CPU、mace-torch、ase）
cd tools/mace && uv sync --python 3.12 && cd ../..

# 2. モデルの取得（ASL に同意したうえで）と変換
curl -L -o models/MACE-OFF23_small.model \
  https://github.com/ACEsuit/mace-off/raw/main/mace_off23/MACE-OFF23_small.model
tools/mace/.venv/Scripts/python tools/mace/export_torchscript.py \
  models/MACE-OFF23_small.model models/MACE-OFF23_small.molopt.pt

# 3. ビルドとテスト（venv の torch を libtorch として使う）
export LIBTORCH="$(cygpath -w "$PWD/tools/mace/.venv/Lib/site-packages/torch")"
export PATH="$PWD/tools/mace/.venv/Lib/site-packages/torch/lib:$PATH"   # 実行時に DLL を探すため
cargo test --release --features mace --test mace_torchscript
cargo run --release --features mace --example mace_optimize
```

- `.model` ファイルは pickle なので、読み込むと任意のコードを実行しうる。信頼できる配布元のものだけを変換する。
- 公式の MACE-OFF23_small を静的に調べたところ、参照しているのは mace、e3nn、torch のクラスと、e3nn が生成した `forward` 関数だけだった。
- tch 0.27 は PyTorch 2.15.0 を前提にしている。版が違うと torch-sys の build script が止まる。
- Linux では `LIBTORCH_USE_PYTORCH=1` でもよい。この場合は PATH にある `python` の torch を使う。

## torch-sys を差し替えている理由

Windows の MSVC で、tch のどの版もそのままでは通らない。

| 版 | 問題 |
|---|---|
| tch 0.27（PyTorch 2.15） | `/std:c++20` でビルドする。ところが `libtch/torch_api.h` が `module` という typedef を使っていて、行頭の `module atm_load(...)` が C++20 のモジュール宣言と解釈され、C2059 / C7586 になる |
| tch 0.26（PyTorch 2.13） | `/std:c++17` でビルドする。ところが PyTorch のヘッダが C++20 を要求するので、C7555 などになる |

- 対応として、0.27.0 の typedef 名を `tch_module` に変えたコピーを `[patch.crates-io]` で使っている。Rust 側から見えるのは不透明なポインタだけなので、ABI は変わらない。
- 上流（2026-12 時点の main）はまだ直っていない。
- `[patch]` が効くのはこのリポジトリをルートにしてビルドするときだけで、crates.io に公開した後の利用者には効かない。上流が直ったらこのコピーを消す。

## TorchScript の契約（interface version 1）

`export_torchscript.py` は MACE を自作の wrapper（`MolOptMace`）で包み、`torch.jit.script` で保存する。Dict の IValue を使わないよう、引数と戻り値は素の Tensor だけにしている。

```text
forward(positions f[N,3] Å, node_index i64[N], edge_index i64[2,E],
        shifts f[E,3] Å, cell f[3,3] Å, compute_force bool)
    -> (energy f[] eV, forces f[N,3] eV/Å)       # 力を計算しないときは forces = 0
r_max() -> float                 # Å
atomic_numbers() -> i64[K]       # one-hot の順番
atomic_energies() -> f[K]        # 孤立原子の参照エネルギー E0（eV）
float_bits() -> int              # 32 / 64
interface_version() -> int       # 1
```

- 辺の向き: `vector = pos[receiver] - pos[sender] + shift`。`edge_index[0]` が sender で、MACE の `get_neighborhood` と同じ。
- 近傍の条件は `|r| < r_max`。r_max ちょうどの辺は包絡関数がゼロになるので、結果に影響しない。
- 精度: 既定は float64。`--dtype float32` も選べる。どちらにしたかは `float_bits` で Rust に伝わる。

## エネルギーの原点と収束判定

- `MacePrediction::energy_ev` はモデルの全エネルギー（E0 を含む）。
- 力場（`MaceBuilder`）が返すのは相互作用エネルギー `E − Σ E0(Z_i)`（kcal/mol）。組成ごとの定数を引いているだけなので、エネルギー差は変わらない。
- 全エネルギーを返さない理由: RDKit の BFGS の収束判定は `max|g·max(|x|,1)| / max(|E|·scale, 1) < force_tol` で、`|E|` が大きいほど甘くなる。
  - 全エネルギー（ブタンで約 −1.0×10⁵ kcal/mol）のままだと、ブタンの最適化が grad rms 2.7 kcal/mol/Å で「収束」と判定された。
  - 相互作用エネルギー（約 −1.3×10³ kcal/mol）にすると 0.024 まで下がる。
- それでも MMFF などより `|E|` は大きい。厳しく収束させたいときは `force_tol` を小さくする。

## 注意点

- **近距離に穴がある。** MACE-OFF23 には ZBL のような近距離の斥力項がない。原子が近づきすぎると、ありえないほど低いエネルギーを出す。
  - 例: ブタンの二面角を 180° から 60° へ、強い拘束（k = 10⁴ kcal/mol/deg²）で一度に引っ張ると、BFGS の最初の大きな一歩で原子がつぶれ、E ≈ −2×10¹² kcal/mol になった。
  - 対策: 目標から遠い強い拘束は避ける。`calc::scan`（`preset_geometry` で先に幾何を合わせる）を使う。テストの `relaxed_dihedral_scan` はこの方法で、gauche − anti = 0.70 kcal/mol になった。
- **明示的な H が必要。** 暗黙の H（`total_hidden_hs() > 0`）がある分子と、モデルが知らない元素はエラーにしている。MACE-OFF23 が扱える元素は H, C, N, O, F, P, S, Cl, Br, I。
- **電荷を入力しない。** MACE-OFF は中性分子で学習されている。形式電荷はモデルに渡していない。
- **周期境界。** `Molecule::cell` があれば周期像を含めて評価する。MACE-OFF は周期境界のない系向けなので、PDB の `CRYST1` が残っていると意図しない結果になる。
- **スレッド。** `CModule` は `Send + Sync` で、1 つの力場を rayon の複数スレッドから同時に呼んでも結果は一致する（テスト `concurrent_evaluation_is_consistent`）。
  - 一方で libtorch は自分でも intra-op スレッドを使う。多数の分子を並列に回すときは `MaceOptions::torch_threads = Some(1)` を勧める。
- **エラー。** 評価中の libtorch のエラーは panic にしている（`Contrib` の戻り値は `f64` で、エラーを返せないため）。
  - 想定される原因（元素、H、座標の数）は build の段階で検査している。
  - `tasks::Engine` 経由のジョブでは、panic は `Error::Job` になる。

## 検証の結果（MACE-OFF23 small, float64）

- `tests/data/mace/mace_off23_small.json`（42 分子）の参照値は、mace-torch の `MACECalculator` で作った。Rust 側との差は最大で |ΔE| = 1.8×10⁻¹² eV、|ΔF| = 5×10⁻¹⁵ eV/Å。
- 勾配は有限差分と一致した。回転と並進でエネルギーは変わらない。
- 配座探索、最適化、二面角スキャンも動くことを確かめた。

## これから（段階 B）

MACE の構造を tch のテンソル演算で Rust に書き直し、state_dict を safetensors から読めるようにする。

- 対象は MACE-OFF23 の `ScaleShiftMACE` で、使われているブロックは次の 2 種類。
  - `RealAgnosticInteractionBlock`
  - `RealAgnosticResidualInteractionBlock`
- 移植するもの:
  - e3nn の実基底の Wigner 3j、球面調和関数（component 正規化）、normalize2mom の定数、`o3.Linear`、`uvu` のテンソル積
  - mace の `SymmetricContraction`。`U_matrix_*` は state_dict に入っている
- 移植した部分には MIT の告知を残す（`LICENSE-MACE.txt`、`LICENSE-E3NN.txt`）。
- 段階 A の TorchScript の出力を基準にして、層ごとに突き合わせる。

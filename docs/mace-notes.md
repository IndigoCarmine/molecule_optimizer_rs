# MACE 実装メモ

`src/ml/mace/`（cargo feature `mace`）で MACE を libtorch の上で動かす。そのための準備、ファイル形式、注意点をまとめる。
2026-12-04 時点。

## 構成

| 部分 | 中身 |
|---|---|
| `src/ml/neighbor.rs` | 近傍リスト（pure Rust、feature の外）。MACE と同じ向きの有向エッジ `sender -> receiver` を返し、周期境界にも対応する |
| `src/ml/mace/mod.rs` | `MaceModel`（読み込んだモデル。`Arc` で共有する）、`MaceBuilder`（`ForceFieldBuilder`）、単位の換算 |
| `src/ml/mace/torchscript.rs` | TorchScript backend（tch の `CModule`） |
| `src/ml/mace/contrib.rs` | `MaceContrib`。系全体を 1 つの不透明な `Contrib` として扱う |
| `tools/mace/` | uv のプロジェクト。export スクリプトと参照値の生成スクリプトを置く（Python が要るのはここだけ） |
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

ビルドと実行には Python を使わない。Python が要るのは、モデルを変換するときの 1 回だけ。

### いちばん簡単な方法：`mace-download` feature

`mace` の代わりに `mace-download` を指定すると、torch-sys の build script が libtorch 2.15.0（CPU 版）を pytorch.org からダウンロードして、`target/<profile>/build/torch-sys-*/out/libtorch` に展開する。`LIBTORCH` も PATH も設定しなくてよい。

```sh
cargo run --release --features mace-download --example mace_optimize
cargo test --release --features mace-download --test mace_torchscript
```

- `cargo run` と `cargo test` は、build script が出力したリンク先のうち `target/` の中にあるものを、自動で PATH（Linux では `LD_LIBRARY_PATH`）に足す。そのため、実行時に DLL が見つかる。
  - 2026-12-04 に Windows で確認した。このとき、`mace_torchscript` の 10 件のテストと `mace_optimize` が通った。
- CUDA 版を使うときは、`TORCH_CUDA_VERSION=cu128` などを指定する。
- `LIBTORCH` が設定されていると、ダウンロードせずにそちらを使う。
- 欠点：
  - ダウンロードした zip のハッシュを確かめない（https で取ってくるだけ）。
  - 展開後は約 940 MB ある。
  - profile ごと（debug と release）に別々にダウンロードされる。
  - `cargo clean` で消える。
- `target/` の外で実行ファイルを単体で動かすときは、下の「配布するとき」と同じく DLL を exe と同じフォルダに置く。
- CI では使わず、SHA-256 を確かめられる下の手動の手順を使う。

### libtorch（公式の単体版）

pytorch.org の libtorch 2.15.0（tch 0.27 が要求する版）を使う。リポジトリの直下に展開し、`.gitignore` に入れておく。

```sh
# Windows, CPU 版（約 200 MB）
curl -L -o libtorch.zip \
  "https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.15.0%2Bcpu.zip"
mkdir libtorch-2.15.0-cpu && unzip -q libtorch.zip -d libtorch-2.15.0-cpu   # → libtorch-2.15.0-cpu/libtorch/
```

- 2026-12-03 に取得した zip の SHA-256 は `390bdedd984c71c6b8120a99f7179269f8c17c4d53a3b00c76c73915eba5412f`。
- Linux 版の URL は `libtorch-shared-with-deps-2.15.0%2Bcpu.zip`。
- CUDA 版は `cpu` の部分を `cu128` などに変える。
- `libtorch/build-version` の版が 2.15.0 でないと、torch-sys の build script が止まる。

### ビルドと実行

```sh
# bash (Git Bash)
export LIBTORCH="$(cygpath -w "$PWD/libtorch-2.15.0-cpu/libtorch")"
export PATH="$PWD/libtorch-2.15.0-cpu/libtorch/lib:$PATH"   # 実行時に DLL (torch_cpu.dll など) を探すため
cargo test --release --features mace --test mace_torchscript
cargo run --release --features mace --example mace_optimize
```

```powershell
# PowerShell
$env:LIBTORCH = "$PWD\libtorch-2.15.0-cpu\libtorch"
$env:Path = "$env:LIBTORCH\lib;$env:Path"
cargo test --release --features mace --test mace_torchscript
```

- 配布するときは、実行ファイルと同じフォルダに `libtorch/lib/*.dll` を置けば PATH を設定しなくてよい。
- Linux では、`LD_LIBRARY_PATH` に `libtorch/lib` を入れる。
- 単体版の代わりに、PyTorch（Python 版）に入っている libtorch も使える。`LIBTORCH` を `site-packages/torch` に向けるか、`LIBTORCH_USE_PYTORCH=1` を指定する。ただしこのリポジトリでは単体版を使う。

### モデルの変換（Python、1 回だけ）

```sh
cd tools/mace && uv sync --python 3.12 && cd ../..        # torch 2.15.0 CPU、mace-torch、ase
curl -L -o models/MACE-OFF23_small.model \
  https://github.com/ACEsuit/mace-off/raw/main/mace_off23/MACE-OFF23_small.model   # ASL に同意したうえで
tools/mace/.venv/Scripts/python tools/mace/export_torchscript.py \
  models/MACE-OFF23_small.model models/MACE-OFF23_small.molopt.pt
```

- 変換した `.molopt.pt` があれば、Python のないマシンでも計算できる。
- venv の PyTorch は、変換と参照値の生成（`gen_mace_reference.py`）にだけ使う。
- `.model` ファイルは pickle なので、読み込むと任意のコードを実行しうる。信頼できる配布元のものだけを変換する。
- 公式の MACE-OFF23_small を静的に調べたところ、参照しているのは mace、e3nn、torch のクラスと、e3nn が生成した `forward` 関数だけだった。

## torch-sys を差し替えている理由

Windows の MSVC で、tch のどの版もそのままでは通らない。

| 版 | 問題 |
|---|---|
| tch 0.27（PyTorch 2.15） | `/std:c++20` でビルドする。ところが `libtch/torch_api.h` が `module` という typedef を使っていて、行頭の `module atm_load(...)` が C++20 のモジュール宣言と解釈され、C2059 / C7586 になる |
| tch 0.26（PyTorch 2.13） | `/std:c++17` でビルドする。ところが PyTorch のヘッダが C++20 を要求するので、C7555 などになる |

- 対応として、0.27.0 の typedef 名を `tch_module` に変えたコピーを `[patch.crates-io]` で使っている。Rust 側から見えるのは不透明なポインタだけなので、ABI は変わらない。
- 上流（2026-12 時点の main）はまだ直っていない。
- `[patch]` が効くのはこのリポジトリをルートにしてビルドするときだけで、crates.io に公開した後の利用者には効かない。上流が直ったらこのコピーを消す。
  - したがって、crates.io から使う利用者は、Windows (MSVC) では `mace` も `mace-download` もビルドできない。Linux と macOS は影響を受けない。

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
  - 拘束がなくても起きていた。RDKit の BFGS は一歩の長さを `100 × max(|x|, 次元)` でしか制限しないので、ETKDG の初期構造から最初の一歩で原子が重なり、E ≈ −10¹⁵ kcal/mol で「収束」することがあった（`tools/mace_fuzz` で 24 分子中 4 分子、2026-12-06）。
  - 対策として、`ForceField::max_point_step`（`Contrib` にも同名のメソッド）を追加した。BFGS と L-BFGS の直線探索で、どの原子の移動もこの距離を超えないよう方向ベクトルを縮める（ASE の `maxstep` と同じ考え方）。
    - `MaceBuilder` の既定は 0.2 Å（ASE と同じ）。`with_max_point_step(None)` で外せる。
    - 既定は `None` で、MMFF と UFF の挙動（RDKit との一致）は変わらない。
    - 同じ seed で比べると、原子がつぶれる分子は 4 件から 0 件になった。回帰テストは `step_limit_keeps_atoms_apart`。
  - 上限があっても防げない例がある。`N=C(N)NC1c2ccc(s2)OON1Cl` の ETKDG 構造（MACE で +15172 kcal/mol、範囲外の歪んだ構造）からは、0.2 Å 以内の小さな歩みでも下り坂が穴まで続き、C–C 0.66 Å、H–H 0.02 Å までつぶれた。
    - 上限を 0.1 Å にしても、勾配スケーリングを切っても同じだった。
    - 最近接原子対の距離にしきい値を設けて試行点を棄却する方法も試したが、つぶれは止まるものの最終エネルギーはリファレンス（ASE: −2076 kcal/mol）より 250〜2700 kcal/mol 低かった。穴の入り口が三重結合と同程度の距離（共有結合半径の和の約 0.8 倍）にあり、しきい値で区別できないため採用していない。
    - ASE が穴に入らなかったのは経路の違いによる。モデルの性質なので、根本的な対策は近距離の斥力項（ZBL など）を足すことになる。ただし、そうするとリファレンスとのエネルギーの一致が崩れる。
- **明示的な H が必要。** 暗黙の H（`total_hidden_hs() > 0`）がある分子と、モデルが知らない元素はエラーにしている。MACE-OFF23 が扱える元素は H, C, N, O, F, P, S, Cl, Br, I。
- **電荷を入力しない。** MACE-OFF は中性分子で学習されている。形式電荷はモデルに渡していない。
- **周期境界。** `Molecule::cell` があれば周期像を含めて評価する。MACE-OFF は周期境界のない系向けなので、PDB の `CRYST1` が残っていると意図しない結果になる。
- **スレッド。** `CModule` は `Send + Sync` で、1 つの力場を rayon の複数スレッドから同時に呼んでも結果は一致する（テスト `concurrent_evaluation_is_consistent`）。
  - 一方で libtorch は自分でも intra-op スレッドを使う。多数の分子を並列に回すときは `MaceOptions::torch_threads = Some(1)` を勧める。
- **エラー。** 評価中の libtorch のエラーは panic にしている（`Contrib` の戻り値は `f64` で、エラーを返せないため）。
  - 想定される原因（元素、H、座標の数）は build の段階で検査している。
  - `tasks::Engine` 経由のジョブでは、panic は `Error::Job` になる。

## 検証の結果（MACE-OFF23 small, float64）

- `tests/data/mace/mace_off23_small.json`（55 構造）の参照値は、mace-torch の `MACECalculator` で作った。テスト `matches_mace_calculator` はすべての構造でエネルギーと力を比べる。

  | 種類 | 数 | 中身 | max \|ΔE\| (eV) | max \|ΔF\| (eV/Å) |
  |---|---|---|---|---|
  | 分子 | 42 | ブタン、パラセタモール、ベンチ用セットの中性分子 | 1.8×10⁻¹² | 3×10⁻¹⁵ |
  | 歪んだ構造 | 8 | 上の 8 分子の座標に σ = 0.1 Å の乱数を足したもの（力が大きい） | 1.8×10⁻¹² | 5×10⁻¹⁴ |
  | 複数分子 | 2 | 二量体（最近接 2.6 Å）と 102 原子のクラスター（近傍リストのセルリスト経路） | 0 | 2×10⁻¹³ |
  | 周期境界 | 3 | 直方体セル、三斜晶セル（分子がセルの外にはみ出す）、カットオフより狭い三斜晶セル | 1.8×10⁻¹² | 1.5×10⁻¹⁴ |

  - 差は倍精度の丸め誤差の大きさ（|E| ≈ 10⁴ eV の 1 ulp が 1.8×10⁻¹²）。
  - 周期境界の構造は、セルを外すとエネルギーが変わることも確かめている（像が実際に効いている）。
  - 参照値を作り直しても、もとの 42 分子の値はビット単位で同じだった。
- 最適化の結果も ASE の `BFGS`（`MACECalculator`、fmax 10⁻³ eV/Å）と比べた（2026-12-04、手作業）。`force_tol` を 10⁻⁷ まで下げると、ブタン −56.430811 eV、パラセタモール −96.016035 eV（相互作用エネルギー）で一致した。
  - 既定の `force_tol` ではパラセタモールが 0.016 kcal/mol 高いところで止まる（「エネルギーの原点と収束判定」を参照）。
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

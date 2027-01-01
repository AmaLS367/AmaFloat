🌐 [English](../../../docs/modifications.md) · [Русский](../ru/modifications.md) · [简体中文](../zh-CN/modifications.md) · **日本語** · [한국어](../ko/modifications.md) · [Español](../es/modifications.md) · [Português (Brasil)](../pt-BR/modifications.md) · [Français](../fr/modifications.md) · [Deutsch](../de/modifications.md) · [Italiano](../it/modifications.md) · [Türkçe](../tr/modifications.md)

[概要](README.md) · [コマンドライン](cli.md) · [サーバー](serving.md) · [拡散モデル](diffusion.md) · [ComfyUI](comfyui.md) · [古い GPU](older-gpus.md) · [隠れた量子化](hidden-quantization.md) · [任意ビット幅と 8 ビット](varbit-and-8bit.md) · [モデルのベンチマーク](model-benchmarks.md) · [コミュニティのベンチマーク](community-benchmarks.md)

> これは翻訳です。[英語の原文](../../modifications.md)と食い違う場合は原文が正しいです。

---

# 🧩 圧縮モデルへの LoRA などの変更

[クイックスタート](#quick-start) · [対応内容](#what-is-supported) · [マージかオーバーレイか](#merge-or-overlay) · [組み合わせ](#combining) · [結果](#results) · [Python と Rust](#python-and-rust) · [拒否されるもの](#what-is-refused) · [内部の仕組み](#under-the-hood)

LoRA、DoRA、Heretic の編集を **`.amaf` モデルに直接**適用します。AmaFloat はテンソルを 1 つずつデコードし、GPU 上で
float32 のまま変更し、元の dtype に丸めて再び符号化します。モデルは展開されず、元のファイルは読み取るだけで、変更が
触れない重みはすべてビットがそのまま残ります。

> [!TIP]
> **一言で:** `amafloat mod merge model/ new-model/ -m my-lora` は新しいモデルを書き出します。
> `amafloat mod overlay model/ my-overlay/ -m my-lora` は変更をモデルの横に置き、サイズは LoRA と同じです。

<a id="quick-start"></a>

## 🚀 クイックスタート

```bash
# What would change, does it fit, how much disk does a merge need? Writes nothing.
amafloat mod info ./qwen3-amaf -m ./my-lora

# A new .amaf model
amafloat mod merge ./qwen3-amaf ./qwen3-styled -m ./my-lora@0.8

# Or an overlay: the model stays as it is
amafloat mod overlay ./qwen3-amaf ./styled -m ./my-lora@0.8
amafloat run ./qwen3-amaf --overlay ./styled      # serve and benchmark take it too

# Change an overlay later
amafloat mod list ./styled
amafloat mod set ./styled my-lora --scale 0.5     # or --off, --on
```

変更は `[種類:]パス[@スケール]` と書きます。パスはファイル、または PEFT が保存するようなディレクトリです。スケールの
デフォルトは 1、つまり公開されたとおりの適用です。

<a id="what-is-supported"></a>

## 📋 対応内容

| 変更 | 自動判別 | ファイル | 照合対象 |
| :--- | :---: | :--- | :--- |
| **LoRA** | はい | PEFT、diffusers、kohya / ComfyUI のキー名 | PEFT 0.22: 同一ビット |
| **rsLoRA** | はい（`use_rslora`） | PEFT | PEFT 0.22: 同一ビット |
| **DoRA** | はい | PEFT（`lora_magnitude_vector`）、`dora_scale` | PEFT 0.22: BF16 は同一ビット、FP16 は最下位で最大 1 の差 |
| **IA³** | はい | PEFT | PEFT 0.22: 同一ビット |
| **Heretic** | はい | `edit_basis.safetensors` | 公開者の `apply_edit_basis.py`、Qwen4-35B-A3B で（[結果](#results)） |
| **Delta** | いいえ: `delta:パス` | 加えるテンソル（モデル内の名前で。`.diff`、`.diff_b` も可） | 直接の演算 |
| **Replacement** | いいえ: `replace:パス` | 新しい値（モデル内の名前で。モデルの dtype なら可） | バイト単位 |

いずれも `.safetensors` と `.amaf` の両方を読めます。

- 🧱 **層:** 線形層、埋め込み層、畳み込み層、GPT-2 の `Conv1D`（`fan_in_fan_out`）、学習済みバイアス、`modules_to_save`、
  `rank_pattern`、`alpha_pattern`。
- 🧠 **MoE:** エキスパートのスタック全体向けアダプタ（PEFT `target_parameters`）と単一エキスパート向け
  （`experts.17.down_proj`）。モデルが全エキスパートを 1 つのテンソルに格納していたり、gate と up の射影を融合していても可。
- 🖼️ **どんなモデルでも:** アーキテクチャではなくテンソル名と形状で決まります。テキストモデルはマルチモーダル版に
  対応付けられ（`model.layers…` と `model.language_model.layers…`）、拡散モデルのプレフィックスも認識します。
- 🔢 **Dtype:** BF16、FP16、F32 の重み。量子化された重みは置き換えのみ可能です。

<a id="merge-or-overlay"></a>

## ⚖️ マージかオーバーレイか

| | マージ（merge） | オーバーレイ（overlay） |
| :--- | :--- | :--- |
| 結果 | 新しい `.amaf` モデル | 変更ファイルを含む小さなディレクトリ |
| ディスク | 変更されたテンソルを含むシャードは丸ごと書き出し、他はハードリンク | 変更ファイルのサイズ |
| 推論 | 通常のモデルと同じ | マージ済みモデルと同じ速度、同じビット |
| 読み込み | 通常のモデルと同じ | 読み込みのたびに編集を計算 |
| 使える場所 | `.amaf` を読むものすべて | `run`、`serve`、`benchmark`、`amafloat.AmafFile` |

> [!NOTE]
> **ハードリンク:** 変更のないシャードは、ディスク上の同じファイルに 2 つの名前が付いたものです。どちらのモデルも
> 自由に削除できます。ファイルをその場で編集しないでください。`--copy` は別々のコピーを作ります。

> [!NOTE]
> **SSD 上のエキスパート**（[ノート PC の Qwen4](big-models-laptop.md#qwen4)）: オーバーレイ付きの初回実行は、変更された
> エキスパートを `<エキスパートファイル>.overlay` に書き出します（オーバーレイとスケールごとに一度）。次のオーバーレイが
> このファイルを置き換えます。

オーバーレイはどのモデル向けに作られたかを記憶し、形状が同じでも別のモデルは拒否します。オーバーレイのマージは
`amafloat mod merge model/ out/ --overlay ./styled` です。

<a id="combining"></a>

## 🔗 組み合わせ

`-m` を繰り返します。変更は**指定した順**に、それぞれ直前までの結果へ適用され、丸めは最後に一度だけ行われます。

```bash
amafloat mod merge ./model ./out -m heretic/edit_basis.safetensors -m ./style-lora@0.6 -m delta:fix.safetensors@-1
```

**スケールの意味:** LoRA、delta、Heretic 編集の強さにはスケールが掛けられます。IA³ の係数は 1 からその値へ向かいます。
DoRA と replacement では、古い重みから新しい重みへ進む割合です。0 では何も変わりません。

<a id="results"></a>

## 📊 結果

**Qwen4-35B-A3B Heretic**、RTX 3050 4 GB、RAM 16 GB、NVMe SSD のノート PC: 1466 テンソル中 52 が変わり、33 シャード中
17 シャードの BF16 重み 14.4 GB が対象です。

| | マージ | オーバーレイ |
| :--- | ---: | ---: |
| 作成時間 | 68.9 s（うち 19.9 s は結果の読み戻し） | 0.1 s 未満 |
| ディスク上の新規データ | 37 GB: 17 シャードを丸ごと書き出し（変更は 9.7 GB）、16 はハードリンク | 0.7 MB。SSD からストリーミングする場合は変更エキスパート 9.8 GB も |
| ピーク RAM（匿名） | 1.1 GB | – |
| 編集に使う VRAM | 384 MiB | 384 MiB |
| エキスパートが SSD にある場合の読み込み | – | 46 s、初回は 89 s。ベースモデルは 34 s |
| エキスパートが SSD にある場合のデコード | – | 6.97 と 6.99 tok/s。ベースモデルは 6.88 と 6.94 |

**公開者のスクリプトとの比較**（3 シャード、変更された重み 12.3 億個）: BF16 値の 99.967 % が一致します。残りは丸めです。

| 厳密な（float64）演算との比較、1 層分のエキスパートのサンプル | 逆方向に丸められた値 |
| :--- | ---: |
| **AmaFloat、CPU と CUDA** | **0.0013 %** |
| CUDA 上の `apply_edit_basis.py` | 0.0051 % |
| CPU 上の `apply_edit_basis.py` | 0.0338 % |

**数値の読み方**

- 🎯 **スクリプトは自分自身のビットも再現しません:** CPU と CUDA の結果は 0.035 % の値で異なります。
- 🔒 **他は何も動きません。** 残り 1414 テンソルは符号化バイトを保ち、元ファイルは前後で比較済みです。
- ⚡ **編集自体は RTX 3050 で 1.4 GB/s です。** マージ時間の半分は新しい重みの符号化と書き込みです。
- 🚀 **推論の代償はありません:** オーバーレイは読み込み時に重みを変えるので、カーネルはこれまでどおり動きます。6 系統の
  合成モデルで、オーバーレイの logits はマージ済みモデルとビット単位で一致します。

<a id="python-and-rust"></a>

## 🐍 Python と Rust

```python
import amafloat   # amafloat-torch

amafloat.merge("model-amaf", "styled", [("style-lora", 0.8), "delta:fix.safetensors"])

amafloat.create_overlay("model-amaf", "overlay", ["style-lora@0.8"])
f = amafloat.AmafFile("model-amaf/model.amaf", overlay="overlay")
f.tensor("model.norm.weight")          # decoded, with the overlay applied
```

大きなモデルの 1 シャードには `model=<ディレクトリ>` を渡してください。変更はその全テンソルに対して検査されます。
実行中の拡散パイプラインで LoRA を切り替えるには [`amafloat.load_lora`](diffusion.md) を使います。

```rust
use amafloat_mods::{Device, Executor, Limits, MergeOptions, ModSpec, Model, Plan, Registry, merge};

let model = Model::open("model-amaf".as_ref())?;
let plan = Plan::new(&model.space, &[ModSpec::new("style-lora").scale(0.8)], &Registry::default())?;
let exec = Executor::new(Device::Auto, Limits::default())?;
merge(&model, &plan, "styled".as_ref(), &exec, &MergeOptions::default(), |line| println!("{line}"))?;
```

**独自フォーマット**は `Format` を実装します。自分のファイルを読み、少数の操作（低ランク積の加算、射影、ノルムの維持や
設定、行のスケール、加算、置換、ブレンド）で変更を記述するか、独自の操作を持ち込みます。
`Registry::default().with(MyFormat)` で渡します。コーデックと GPU コードは変わりません。

<a id="what-is-refused"></a>

## 🚫 拒否されるもの

黙ってスキップされるものはありません。次の場合、AmaFloat は停止してテンソル名を示し、中途半端な出力を残しません。

- ファイルのキーがモデルのどこにも対応しない、または複数のテンソルを指し得る。
- 形状、ランク、設定フィールドが合わない。
- 重みが無限大や NaN になる。
- 結果を置くディスク容量がない。

非対応: LoHa、LoKr、OFT、VeRA、trainable tokens、中間テンソルを持つ LoCon、PiSSA、OLoRA、CorDA、LoftQ、LoRA-GA で
初期化したアダプタ（ベースの重みも変えるため）、層の複製、pickle ファイル（`adapter_model.bin`）。オーバーレイは
Gemma 4 の層ごとの埋め込みテーブルを変更できません（ファイルから行単位で読むため）。代わりにマージしてください。

> [!IMPORTANT]
> アダプタは、どの重みで学習されたかを記録していません。名前、形状、設定は検査され、ベースモデル名は表示されますが、
> 同じアーキテクチャの別のファインチューン向けの LoRA でも適合してしまいます。

<a id="under-the-hood"></a>

## 🔍 内部の仕組み

- **マージ**は、変更のないテンソルの符号化バイトをそのままコピーします。出力ファイルは完成して初めて名前が付き、その後
  結果を読み戻します。変更テンソルは計算値にデコードされ、他は同じバイトでなければなりません。`--no-verify` で省略できます。
- **メモリ:** テンソルは空き VRAM に収まるブロック単位で編集します（`--vram` で上限指定）。CUDA ビルドや GPU がない、
  または VRAM が足りない場合は CPU が同じ作業をします（`--device cpu`）。
- **CPU と CUDA は同じビットを出します。** すべての和の順序と精度が固定されているので、あるマシンでのマージは別のマシンの
  オーバーレイと一致します。
- **CUDA** にはソースビルドが必要です: `cargo build --release -p amafloat-cli --features cuda`。`amafloat` の wheel は CPU で編集し、`amafloat-torch` はどちらでも編集します。
- `python scripts/verify_mods.py` で PEFT との比較を再現できます。

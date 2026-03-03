# Rotation Analysis (Complex FFT)

ビブリオ菌の重心軌跡 `(x, y)` から複素フーリエ変換を行い、回転の周波数スペクトルを可視化します。

## 1. 必要な前提
- 入力は空白/タブ区切りの数値テキスト (`.txt`)
- 周波数をHzで出すにはサンプリング周期が必要
  - `time`列がある: `--time-col` を指定
  - `frame`列しかない: `--fps` または `--fps-file` を指定

## 2. このデータの列定義（0始まり）
- `00`: frame
- `01`: Ax
- `02`: X-peak
- `03`: wx
- `04`: base-x
- `05`: Ay
- `06`: Y-peak
- `07`: wy
- `08`: base-y
- `09`: X-residue
- `10`: Y-residue
- `11`: error(0 or 1)

スクリプト側の列指定は **1始まり** です。  
デフォルトは `x=3 (X-peak), y=7 (Y-peak), frame=1, error=12` になっています。

## 3. セットアップ
```bash
cd /Users/user/lab/rotation-analysis-cft
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
```

## 4. 実行例（今回: 12500 fps）

```bash
python rotation_fft.py \
  --input "/Users/user/Desktop/大学院/石島研/cell_S3-1.avi-.txt" \
  --fps 12500 \
  --min-freq 1 --max-freq 500 \
  --output spectrum_cell_S3-1.png
```

`error` 列はデフォルトで `0` の行だけ使います（`1` は除外）。

## 5. fpsを別ファイルから与える場合
例: `fps.txt` に `12500` と書いておく

```bash
python rotation_fft.py \
  --input "/path/to/data.txt" \
  --fps-file "/path/to/fps.txt" \
  --output spectrum.png
```

`--fps-file` は先頭に見つかった数値をfpsとして使います。

## 6. オプション
- 解析区間を限定: `--start 10 --end 70`
- 時刻列を使う: `--time-col 1`（この場合 `--fps` 不要）
- 窓なしFFT: `--no-window`
- errorフィルタ無効化: `--no-error-filter`
- 列を手動変更: `--x-col ... --y-col ... --frame-col ...`

## 7. 注意点（重要）
- `fps` が実際と違うと、ピーク周波数[Hz]がそのままズレます。
- `X-peak/Y-peak` を座標として使う前提ですが、必要なら `X-residue/Y-residue` 等に切替できます。
- 長時間データでは低周波ドリフトが出るため、区間切り出し（`--start/--end`）が有効です。

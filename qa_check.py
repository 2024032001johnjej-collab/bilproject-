import os, re, numpy as np, rasterio, pandas as pd
base = r'd:\John bright\Bil\bil mini project\bil project'
os.chdir(base)

for idx in ['NDVI','NDWI','NDBI']:
    folder = os.path.join('output', idx)
    years=[]
    stats=[]
    if not os.path.isdir(folder):
        print(f'{idx}: missing folder')
        continue
    for fn in sorted(os.listdir(folder)):
        if not fn.lower().endswith('.tif'):
            continue
        m = re.search(r'(19|20)\d{2}', fn)
        if not m:
            continue
        y=int(m.group(0))
        years.append(y)
        with rasterio.open(os.path.join(folder, fn)) as src:
            arr = src.read(1).astype('float32')
            nodata = src.nodata
            if nodata is not None:
                arr[arr == nodata] = np.nan
            valid = np.isfinite(arr)
            if valid.any():
                stats.append((y, float(np.nanmin(arr)), float(np.nanmax(arr)), float(np.nanmean(arr)), float(valid.mean()*100)))
    print(f'\n{idx} years: {years}')
    if stats:
        bad = [s for s in stats if s[1] < -1.001 or s[2] > 1.001]
        print(f'{idx} range_violations: {len(bad)}')
        print(f'{idx} sample_stats: {stats[:2]} ... {stats[-2:]}')

for csv in ['ndvi_timeseries.csv','ndwi_timeseries.csv','ndbi_timeseries.csv']:
    if not os.path.exists(csv):
        print(f'\n{csv} missing')
        continue
    df = pd.read_csv(csv)
    print(f'\n{csv} rows {len(df)} year_minmax {(df["Year"].min(), df["Year"].max())}')
    print(f'dup_years {int(df["Year"].duplicated().sum())}')

for y in [2030,2035,2040,2045,2050]:
    fp = f'predicted_{y}.tif'
    if not os.path.exists(fp):
        print(f'{fp} missing')
        continue
    with rasterio.open(fp) as src:
        arr = src.read(1)
    uniq = np.unique(arr)
    urban_pct = float((arr > 0.5).mean()*100)
    print(f'{fp} unique {uniq[:10]} countuniq {len(uniq)} urban_pct {urban_pct:.2f}')

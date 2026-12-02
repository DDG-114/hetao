# GEFCom JMA 每周集合云量和降水量

使用京都大学档案的 JMA 原始全球 EPSW GRIB2。档案覆盖每日 12 UTC 初始化和 2014 年升级后新增的 00 UTC 初始化。在 2.5° 网格读取站点周边 9 个格点和 0 至 96 小时时效。集合从原生 51 或 27 个成员中固定取控制成员及 5 对正负扰动成员，按原生文件的成员组顺序均匀选取。通过独立 ecCodes 解读两个升级前后的完整原始文件，逐值核对区域切片。

主测试用镜像文件的 HTTP Last-Modified 时刻与距初始化至少 6 小时为发布条件。24 小时敏感性测试保持主测试冻结回归器与权重。预报区间中心在同一可用周期的两个原生 12 小时云量时效之间线性插值，降水量为对应 12 小时累计原生量之差。站点处用论文坐标和最近四个格点获取集合均值、离散程度、晴天与阴天频次及降雨概率。这些是粗分辨率天气变量，分数用原始逐小时电表和原任务计分掩码复算。

按原任务时钟、训练和验证段冻结，比较冻结的 NOAA CFSv2 与同规格有无 EPSW 的两个残差回归器。保留第四小时、UTC 及东澳当地日前窗口和每次起报的 72 小时日序列。以 15 个独立月度块及三个电站计算精度，与原基线逐行核对。

[JMA EPSW 原始数据格式](https://www.jma-net.go.jp/common/catalogue/format/FcdNwpGrbEpswRgl_format.pdf)

[2013 年发布文件](https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/2013/04/01/) · [2014 年发布文件](https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/2014/03/15/)

## 复现

使用多周期短波实验的 `geo_common` 参数。月集合和周集合共享模型拟合、冻结和评分流程，分别读取及审计各自的原始预报。

~~~bash
python -m pip install eccodes
python -m open_solar.jma_epsw --output "$WEATHER/JMA_EPSW/archive"
python -m open_solar.check_epsw_native --source "$WEATHER/JMA_EPSW/archive" \
  --output "$RUN/epsw_native" 2013-04-01T12:00 2014-03-15T00:00
python -m open_solar.epsw_coverage --source "$WEATHER/JMA_EPSW/archive" \
  --reference "$RUN/cfs_shortwave" --output "$RUN/epsw_coverage.json"
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_eps1 "${geo_common[@]}" --ensemble weekly --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" \
    --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --eps-dataset "$WEATHER/JMA_EPSW/archive/canberra_epsw.npz" \
    --eps-manifest "$WEATHER/JMA_EPSW/archive/source.json" \
    --eps-registration docs/protocols/gefcom_jma_epsw.md \
    --native-checks "$RUN/epsw_native/native_checks.json" --output "$RUN/jma_epsw"
done
python -m open_solar.summarize_epsw --output "$RUN/jma_epsw" --coverage "$RUN/epsw_coverage.json"
~~~

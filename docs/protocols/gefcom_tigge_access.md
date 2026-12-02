# GEFCom 下一轮欧洲集合天气输入

原赛天气发布时间对照在 15 个原赛月量出了 3.70 个百分点的差距。下一轮检验前夜能够实际取得的多成员云量和辐射预报。先检查发布时间、变量和原始报文，再在相同 15 个任务上比较验证段固定的模型。当前成绩保留六小时业务天气的结果。[发布时间对照](../results/GEFCom原赛天气发布时间对照.csv)

ECMWF 的 TIGGE 公共归档在模式起报后延迟 48 小时开放。面向公共数据的回放以该延迟为下界，只选在预测发布时已开放的周期。实际取得时间晚于这个下界时，使用较晚时刻。集合的中位数、分位数和成员离散程度用于表征次日辐射的不确定性。[ECMWF TIGGE FAQ](https://confluence.ecmwf.int/spaces/TIGGE/pages/40797492/FAQ) · [ECMWF 数据表](https://ecds.ecmwf.int/datasets/tigge-forecasts?tab=download)

已核对 2012 年 3 月 30 日至 2014 年 6 月 30 日的 823 天。官方目录每天列出 00 和 12 UTC 两个周期，控制预报与扰动预报均列出总云量、地表净太阳辐射，以及从第 48 小时至第 144 小时每 6 小时一个的 17 个时效。净太阳辐射的物理量与地面向下短波辐射有区别，进入模型时为它单独保留变量和累积区间。目录声明的覆盖仍需与返回的 GRIB 逐日核对。[机器可读的目录复核](../results/GEFCom欧洲集合天气目录.json)

最小样例选择 2013 年 4 月 1 日 12 UTC 的控制预报、第 54 小时和东澳子区域。ECMWF 的公共目录返回了本次请求所用的全部参数，无账号调用数据下载端点返回 401，并要求登录。当前四台电脑（本机和三台学校服务器）的标准配置中均未发现 ECDS 下载账号。已有 ECDS 访问配置的环境可以直接运行样例。[请求参数](gefcom_tigge_sample.json) · [官方访问说明](https://confluence.ecmwf.int/pages/viewpage.action?pageId=453683015)

~~~bash
python -m open_solar.tigge_inventory --output tigge_availability.json

python - <<'PY'
import json
from pathlib import Path
import cdsapi

query = json.loads(Path("docs/protocols/gefcom_tigge_sample.json").read_text())
client = cdsapi.Client(url="https://ecds.ecmwf.int/api")
client.retrieve("tigge-forecasts", query).download("ecmwf_tigge_20130401_12_f054.grib")
PY
~~~

取得样例后先检查原始周期、有效时刻、单位和覆盖区域，再按原赛任务分组获取天气。次日放出的原赛专属天气与目标日的实测功率只用于回测评分和对照。训练、验证、测试沿用各任务的 6:1:3 划分，原赛月另做互不重叠的逐站评分。

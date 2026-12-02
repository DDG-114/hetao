# Stanford 日照透过率连续校准验证

使用已登记的四成员 GEFS 前后时次差和优先西侧可见云掩膜。用训练期的日照发电比例直接拟合连续透过率，比较相同规格模型在基本天气和全部已发布天气条件下给出的期望差值。按当地中午附近较高的日照发电幅度加权。两支回归均限七叶、140 次迭代。透过率差固定裁在正负 0.25 之间，换算为功率后校准此前验证固定的西侧云掩膜和时次订正预测。沿用连续日期验证和最低月优先。先在 8 月 9 日至 9 月 12 日验证段比较校准和已冻结对照，选择后才运行正式测试。若验证选择对照，沿用原测试输出。

沿用前后两期 GEFS 回放的参数及西侧云掩膜，额外指定已冻结的西侧时次订正对照。

~~~bash
for phase in fit test delay; do
  python -m open_solar.transmission_mean "${common[@]}" --phase "$phase" \
    --satellites "$WEATHER/GOES_west_priority/stanford_goes_west_priority.json" \
    --front-registration docs/protocols/skippd_transmission_mean.md \
    --gefs "$WEATHER/GEFS_front/stanford_gefs_front.npz" --gefs-source "$WEATHER/GEFS_front/source.json" \
    --prior-gefs "$WEATHER/GEFS_prior18/stanford_gefs_front.npz" --prior-source "$WEATHER/GEFS_prior18/source.json" \
    --incumbent-risk-fit "$RUN/revision_west/skippd_2019/d1" \
    --calibrate-risk-effect --output "$RUN/transmission_mean"
done
~~~

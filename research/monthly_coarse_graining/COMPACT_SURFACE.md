# 暖区单活动 PFT 的紧凑地表属性过程

`compact_surface.py` 保留 CONDVEG 的原动态粗糙度、MODIS 土壤背景与植被反照率权重，并把下一步真正使用的地表状态显式返回。适用范围为论文设置 `IMPOSE_AZE=FALSE`、`ROUGH_DYN=TRUE`、`ALB_BG_MODIS=TRUE`、`ALB_BARE_MODEL=FALSE`、`OK_EXPLICITSNOW=TRUE`，无非生物面积、无雪，PFT14 面积为 1。裸地指 PFT14 下的未覆盖部分。此情形 `veget_max` 两槽为 `[0,1]`，实际 `veget[:,1]` 随 LAI 等植被状态改变。

## 接口、状态和时钟

- `compact_surface_state_from_packet(packet)` 从一次真实年界或重启的驱动 albedo 和 DIFFUCO 粗糙度初始化状态，核对驱动与 ENERBIL 两个 albedo 拷贝。初始化的 `emis` 来自原固定值 1。`roughheight_pft` 裸地槽原源未赋值，原交付中确为 NaN。紧凑模块只在这个无活动、原分支未读取的槽设置有限零值；PFT14 的粗糙高度保持原物理值。
- `build_static(packet, run_def_values)` 从原有效配置读叶片可见光/NIR 反照率、`MIN_WIND`、`HEIGHT_DISPLACEMENT`、`Z0_BARE`、`Z0_ICE`，并从实际重启读取本站 `soilalbedo_bg`。源 `condveg_initialize` 先尝试读取重启背景图值，缺值才读图。本站两个年初窗口的背景值在各自 96 帧恒定；虽然源注释称背景图对应当前月，初始化和主进程没有逐步更新这张背景图。
- `compact_surface_step(veget, veget_max, lai, height, zlev, temp_air, pb, u, v, static, snowdz=..., drysoil_frac=...)` 消费当步实际植被和驱动空气，在水文之后执行。同一步热过程取得 CONDVEG 的雪分数；CONDVEG 所用温度为驱动空气温度，土温等通过下一步能量/水文边界传递。`veget/veget_max/lai/height` 为 B×2 的裸地与 PFT14 两槽，`zlev/temp_air/pb/u/v` 为 B，其中高度和风单位 m、m s⁻¹，气温 K，气压 hPa。驱动空气是已按源方法修正的当前实际风和高度场。雪深 B×3 检查为零，雪覆盖和非生物雪分数原式为零，雪年龄、雪密度和雪光学参数在该分支对地表属性无影响。
- `.next_state` 包含 `albedo`（B×2）、`emis`（B）、`z0m/z0h/roughheight`（B，m）、`roughheight_pft`（B×2，m）、`frac_snow_veg`（B）、`frac_snow_nobio`（B×1）。`alb_bare/alb_veget` 是当前波段诊断；`drysoil_frac` 是当前水文诊断，未供给时可为空。本配置的 MODIS albedo 不依赖 `drysoil_frac`，也无需将其作为下一步地表状态。
- `surface_swnet(state, swdown)` 以已持有的上一步 albedo 和当前时刻 SWdown 计算 ENERBIL 当步净短波 `(1−(albedo_vis+albedo_nir)/2)×swdown`。全年第一步使用原重启/初始化地表值。当前 CONDVEG 输出的 albedo、z0 和粗糙高度均供下一步，不用它们重算已经完成的当前 ENERBIL。
- `litter_drysoil_frac(litter, dz_mm, njsc=2)` 可用紧凑水文的 top-4 积分水量 `litter` 和原层距 `dz_mm` 重建步后干土比例。以同一个 HYDROL 积分 stencil 计算 USDA 2 类土对应的 `awet/adry` 两个阈值。湿阈值高于干阈值时，原式 `1+clip((dry−litter)/(wet−dry),−1,0)`，其余返回 0。这个诊断在本配置可独立恢复，适合比较原过程输出。

## 源代码

Fortran 以下路径均位于 `fortran_source/ORCHIDEE/`。

- `src_sechiba/sechiba.f90::sechiba_main:997–1075,1084–1118`，先扩散和能量，再水文、地表属性、土壤热。`slowproc.f90:1116–1122` 汇总实际裸地面积，当前情形可直接写为 `1−veget(PFT14)`。
- `src_sechiba/condveg.f90::condveg_initialize:180–193,264–269`，背景土壤反照率重启读取和 `emis_scal=1`。`condveg_main:398–435` 按序生成雪覆盖、发射率、动态粗糙度、反照率。`condveg_frac_snow:878–894` 明确雪深为零的输出，`condveg_albedo:690–720` 明确 MODIS 背景及植被的权重；最终雪/非生物混合在 `condveg_albedo:797–839`。`condveg_z0cdrag_dyn:1578–1718` 是原动态粗糙度，受 LAI、植被覆盖、高度、当前温压和当前实际风共同影响。
- `src_driver/dim2_driver.f90:914–920,1159–1168` 当步以已有地表反照率及当前短波入射量计算 SWnet，第一步在读取原重启后重算。`src_sechiba/hydrol.f90::hydrol_diag_soil:9112–9156` 由各活动土块 litter 和两个阈值计算干土比例。
- JAX `jax_orchidee/sechiba/condveg.py:104–130,265–325,350–503,1059–1086,1122–1138` 提供相应过程及已审计参数解析。`jax_orchidee/sechiba/enerbil.py:1706–1723` 提供原 driver SWnet。`jax_orchidee/sechiba/hydrol.py:7782–7796,7840–7877,8207–8219` 提供干土阈值、积分及诊断。`jax_orchidee/driver/orchestration.py:3649–3663,3687–3688,7518–7553` 对应源耦合及状态传递。

## 验证

完整 14 槽原 `condveg_main_minimal` 的一帧合成暖区对照与紧凑两槽原值逐项最大绝差为 0。改变 `drysoil_frac` 时，原 MODIS 反照率保持完全相同。非零雪深的输入负检验会拒绝该紧凑分支。

实际 109（2002）及 359（1963）两站各连续 96 个半小时，从各自 `roll_20261219/bundles/{109,359}-control/start.pkl` 初始化；使用 `compact_20261219/frames-v2/{109,359}/boundary.npz` 同起点两日零改动补采的逐步真实驱动空气、植被和水文。首步的保存 albedo/粗糙度对应原年首入口；此后只传递本模块产生的地表状态，不替换所供给的下一步 albedo 或粗糙度。干土比例独立从每步原水文输出 litter 重算。192 帧全部下列量与记录逐值一致，最大绝差均为 0，包括第 1、48、49、96 半小时入口和输出。

| 量 | 109 两日范围 | 359 两日范围 |
|---|---:|---:|
| 可见光 albedo | 0.0650802–0.0651094 | 0.0409855–0.0409894 |
| NIR albedo | 0.2119559–0.2119731 | 0.2215113–0.2215282 |
| z0m（m） | 2.65075–2.65141 | 2.835379–2.835382 |
| z0h（m） | 0.001455–0.001675 | 0.001494–0.001501 |
| roughheight（m） | 10.2 | 10.2 |
| emis | 1 | 1 |
| SWnet（W m⁻²） | 0–666.718 | 0–648.764 |
| drysoil_frac | 1 | 0.425962–0.963057 |

还直接核对了两波段背景/植被分量、PFT14 专属粗糙高度及下一步驱动风所用 z0。两站原叶反照率常数为 0.0397/0.227，PFT14 高度为 30 m，`HEIGHT_DISPLACEMENT=0.66`，因而两日粗糙高度均为 10.2 m。实际 z0h 仍随风、温压、植被改变。上表不覆盖不同 PFT、分数非生物面积、积雪或其他 albedo/roughness 配置；完整耦合中仍应使用已经结算的真实当天植被和水文。

ORCJAX，JAX 0.10.1、NumPy 2.4.6、CPU18、双精度、工作树 `56eeeec6`。一次进程含合成对照、检查编译及两站验证，墙钟 7.11 s、CPU 7.03 s、峰值工作集 488.44 MiB。`outputs/research/monthly_coarse_graining/compact_20261219/surface/observed.json` 保存两站全部比较误差、日界帧及输入 SHA256；`synthetic.json` 和 `runtime.json` 保存合成结果、运行身份和代码 SHA256。

```powershell
$env:PJRT_NPROC = '1'
$env:JAX_ENABLE_X64 = 'true'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
conda run -n ORCJAX --no-capture-output python -B -c "import psutil,sys,runpy; psutil.Process().cpu_affinity([18]); sys.argv=['tests/test_monthly_compact_surface.py','--output','E:/ORCHIDEE-MAN-JAX/outputs/research/monthly_coarse_graining/compact_20261219/surface']; runpy.run_path('tests/test_monthly_compact_surface.py',run_name='__main__')"
```

<div align="center">

# 水下岩缝 · Open Water

**Three.js × 手写 WebGPU 光追的水下峡谷鱼缸**

[![Three.js](https://img.shields.io/badge/Three.js-r170-049EF4?logo=three.js&logoColor=white)](https://threejs.org/)
[![WebGPU](https://img.shields.io/badge/WebGPU-Ray%20Tracing-005A9C)](https://www.w3.org/TR/webgpu/)
[![License](https://img.shields.io/badge/License-PolyForm%20Strict%201.0.0-red)](LICENSE)

![水下岩缝 · Open Water](docs/hero.jpg)

</div>

> 两侧苔藓岩壁夹出一条竖向水下峡谷，阳光从水面透下来，金鱼群在光里慢慢游，底部亮沙光斑。
> 程序化场景 + 真实鱼模。**默认走手写 WebGPU 光线追踪**，浏览器不支持时自动退回 Three.js WebGL 管线。

## 特性

- **手写 WebGPU 光线追踪**：光栅 G-buffer + compute shader 里做 BVH 遍历，求软阴影 / AO / 一次反射；不支持 WebGPU 自动回退 WebGL。
- **程序化水下场景**：岩壁（苔藓顶点色）、沙底、碎石、水面（斯涅尔窗 / 天空 / 太阳 / 平面反射）、约 11,500 片实例化叶片 + 860 条带状草、气泡（CPU 物理：浮力 / 膨胀 / 分裂 / 合并 / 破裂）、浮尘、体积光。
- **真实鱼群**：金鱼（8,912 顶点 / 17,660 三角，照片贴图 + 程序化虹膜/鳞片高光 + 4 种花色 + 样条生成的 5 片半透明鳍），桌面 12 条 / 竖屏 8 条；`?fivefish=1` 可切回 5 种 CC0 鱼。
- **鱼的性格与情绪**：每条鱼带 LAZY / SPURT / BOLD / SOCIAL / WANDER 性格，情绪状态机（巡游 / 慢漂 / 歇 / 爆冲），会互相惊扰、被食物唤醒。
- **交互**：移动指针引鱼、点击投喂、点击沙底翻沙、滚轮缩放、空格散开；手机竖屏适配（短边 <700px 自动降配）。
- **HDR 后期**：半分辨率体积光（阴影贴图光线步进 × 焦散条纹）、SSAO、5 级 bloom、ACES 调色、暗角 + 颗粒。

## 快速开始

```bash
git clone https://github.com/czhmisaka/aquarium.git
cd aquarium
python3 serve.py 8898 .
```

打开 <http://127.0.0.1:8898/>。无头/低配或想对比旧管线时加 `?webgl=1`。

> **WebGPU 只在安全上下文可用**：`http://127.0.0.1` / `https://`。局域网里用手机看光追需 HTTPS：
> `python3 serve.py 8898 . --tls cert.pem key.pem`（自签证书首次打开需手动信任）。

### URL 参数

| 参数 | 作用 |
|---|---|
| `?rt=1` | 强制 WebGPU 光追 |
| `?webgl=1` / `?fallback=1` | 强制 Three.js WebGL 管线 |
| `?fivefish=1` | 回退到 5 种 CC0 鱼（不用金鱼模型） |
| `?q=0.2..1` | 画质（贴图尺寸 / 细节 / 鱼数），默认 1（触屏默认 0.55） |
| `?msaa=N` | 覆盖 MSAA 采样数 |
| `?noguard` | 关闭帧率守卫（无头 / SwiftShader 用） |
| `?offscreen=1` | RT 渲染到纹理（无头下 `readFrame()` 读回，见 DEVLOG） |

## 操作

| 操作 | 效果 |
|---|---|
| 移动鼠标 / 手指 | 鱼群跟着指针游 |
| 点击 / 轻触 | 投喂（橙色饵料，鱼群聚拢抢食） |
| `F` / 投喂按钮 | 投喂 |
| `G` / 点击沙底 / 翻沙按钮 | 翻沙 |
| 滚轮 / 双指 | 拉近拉远（以指针下方场景为中心缩放） |
| `空格` / 散开按钮 | 鱼群散开 |

## 渲染管线

**WebGPU 光追（默认，`?rt=1`）**

1. 光栅 G-buffer：位置 / 法线 / 材质 id / 深度
2. 每像素光追计算着色器：自写 BVH 遍历（静态场景一个全局 BVH，鱼用实例球预剔除 + 物种局部 BVH）→ 软阴影 + AO + 一次反射
3. 16 步体积光 ray-march，每步真实遮挡
4. 深度感知去噪 → 合成（水体吸收 / 雾）+ 粒子 → bloom 金字塔 → ACES
5. 帧节流：单飞 + 提交后 `onSubmittedWorkDone()`，防止队列无限增长

**Three.js WebGL（回退，`?webgl=1`）**

水面平面反射 → HDR 场景（float target + MSAA 4x）→ 半分辨率体积光 30 步 → SSAO → 5 级 bloom → ACES 调色。

## 性能（实测，RTX 3080）

| 场景 | 三角面 | draw call | 帧率 |
|---|---|---|---|
| 桌面 1280×760 @1x，MSAA 4 | 669,099 | 14 | 43–58 fps |
| 竖屏 430×932 @2x（自动降配） | 393,019 | 14 | 60 fps |

> 无头 SwiftShader 上 RT 一帧约 100 s，那是软渲染，不代表真机性能。

## 目录结构

```
index.html            页面 + HUD + import map（three r170，本地 vendor/）
serve.py              静态服务器（no-cache 头、.glb MIME、--tls / --redirect-to-https）
vendor/               three.module.min.js + jsm addons（MIT）
assets/               鱼模型（glb）、贴图、金鱼网格 refish_body.bin、参考站素材
src/
  main.js             渲染器 / 相机 / 灯光 / 交互 / 主循环（WebGL 路径入口）
  config.js           场景布局常量 / 墙形函数
  util.js detail.js   噪声 / fbm / 可平铺细节贴图
  environment.js      岩壁、沙底、碎石、气泡、海雪、苔藓壳
  water.js            水面（斯涅尔窗 + 天空 + 太阳 + 平面反射）
  foliage.js          实例化叶片 + 背光透射
  fish.js             鱼群 AI（性格 / 情绪）、摆尾与群游
  refish.js           金鱼模型 / 鳍生成 / 着色器
  habitat.js photos.js 竖屏实拍远景、岩壁照片贴图
  bubbles.js flow.js  气泡 CPU 物理、流场
  post.js             HDR 体积光 / SSAO / bloom / ACES
  rt/                 WebGPU 光追：bvh.js scene.js wgsl.js renderer.js app.js
tools/                资产重建 / 打包 / 离线预览脚本
blender/              旧锦鲤模型与预览图（备份）
DEVLOG.md             v11–v16 完整开发记录（改动、剖面、踩坑）
```

## 开发日志

完整的版本记录（v11–v16、每轮改动、性能剖面、踩坑）见 **[DEVLOG.md](DEVLOG.md)**。

## 许可证

**PolyForm Strict License 1.0.0** —— 仅限**非商业用途**；**禁止分发**；**禁止修改或基于本软件创作新作品**。详见 [LICENSE](LICENSE)。

> 注意：这不是 OSI 认证的开源许可证（OSI 开源许可证均允许商用）；本项目为 **source-available**，严格禁止商业使用。
> 第三方组件（Three.js、CC0 鱼模型）保留各自许可证，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 致谢

- [Three.js](https://threejs.org/)（MIT）
- [Khronos glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) 的 BarramundiFish（CC0）
- [poly.pizza](https://poly.pizza/) 的 goldfish / piranha / trout / kingfish（CC0）
- 参考站「洄光 · 水草金鱼缸」在美术与交互上的对照

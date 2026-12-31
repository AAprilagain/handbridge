# 手势彩蛋（含剧透）

在「手势映射 → 双手组合」启用双手组合识别，在「设置 → 常规与校准」勾选「显示手势彩蛋」。建议先用「启动预览」尝试，这样即使手势已绑定快捷键，也不会操作桌面。

## 双手姿势

手腕和指尖都要入镜。每个动作默认保持约 0.2 秒，等特效出现再换手型。保持同一动作只会触发一次。

| 彩蛋 | 触发方式 |
| --- | --- |
| 双生烟花 | 双手分开、掌心朝向镜头，两手同时举起食指和中指，张开成 V |
| 霓虹节拍 | 双手分开，同时竖起食指和小指，收起中指和无名指 |
| 落樱 | 双手分开，各自只竖起小指 |
| 指尖星球 | 两手只伸出食指，从左右水平指向对方，两指尖轻碰 |

## 连续动作

两个动作要在 2.5 秒内先后确认，中间保持双手入镜，直接换手型。第二个动作会变出新的特效。

| 彩蛋 | 动作顺序 |
| --- | --- |
| 彩虹桥 | 双手比心 → 双手比 V |
| 流星雨 | 双手比 V → 双手竖起食指和小指 |
| 时空门 | 双手竖起食指和小指 → 两根食指水平相碰 |

这七种彩蛋只播放动画。自定义组合优先，已给比心绑定的快捷键在控制模式下仍会触发。

## 隐藏结印

相邻两印的确认间隔不超过 3 秒。中间步骤有闪光提示，完成最后一印后释放特效。

| 忍术 | 结印顺序 | 最后一印的效果 |
| --- | --- | --- |
| [千鸟](https://narutowiki.org/zh-hans/jutsu/chidori) | 丑 → 卯 → 申 | 蓝白电流聚到掌心，向外分叉 |
| [火遁 · 豪火球之术](https://naruto.neoseeker.com/wiki/Fire_Release_Techniques) | 巳 → 未 → 申 → 亥 → 午 → 寅 | 火球加速前冲，爆开后散出火星 |
| [火遁 · 龙火之术](https://narutowiki.org/zh-hans/jutsu/fire-release-dragon-fire-technique) | 巳 → 辰 → 卯 → 寅 | 狭长火束沿引线射出，在前端爆燃 |
| [通灵之术](https://narutowiki.org/zh-hans/jutsu/summoning-technique) | 亥 → 戌 → 酉 → 申 → 未 | 黑色纹路向外铺开，白烟涌起 |

单印可直接体验[午印的豪火灭却](https://narutowiki.org/zh-hans/jutsu/fire-release-great-fire-annihilation)、[子印的影子模仿术](https://narutowiki.org/zh-hans/jutsu/shadow-imitation-technique)和[十字印的影分身](https://www.taptap.cn/moment/15229163464036281)。体验影分身时，请站在画面中央。白烟散开时，程序会短暂将实时画面的中间三分之一复制到两侧，不保存图像。也可单做寅、申、未，分别快速预览豪火球、千鸟、通灵的收尾效果。其余单印只闪光确认。

手型参考[忍里结印说明](https://en.awajiisland.pasonagroup.co.jp/practicing-the-art-of-naruto-hand-signs-on-awaji-island/)和[中文结印图解](https://acg.gamersky.com/otaku/data/201505/579256.shtml)。为了让单摄像头同时看见两只手，部分手型简化了手指交扣。双手和手腕尽量完整入镜，掌根留一点间距。默认只播放动画。在 **手势映射 → 双手组合** 勾选「更多手势」可以给单印绑定快捷键，连印过程中各印的绑定也会生效。自定义组合优先。

释放动画结合了 [Hitokage Production 的独立特效素材](https://hitokageproduction.com/stock/video)、Kenney 的[烟雾](https://kenney.nl/assets/smoke-particles)和[游戏粒子](https://kenney.nl/assets/particle-pack)，以及程序绘制的光晕、影子和通灵纹路。影分身的白烟向两侧散开，千鸟的电弧从掌心向外分叉。8 组无声动画和 10 张粒子贴图随项目提供，启动时在后台加载，使用时不联网。缺少粒子贴图时会跳过对应图层，主动画无法解码时会使用程序绘制的版本。[素材来源、使用条件和生成步骤](handbridge/assets/vfx/README.md)。

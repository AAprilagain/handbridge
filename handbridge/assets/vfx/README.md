# HandBridge release effects

## Game particles

The Naruto fan mod [Shinobi Jutsu for Mount & Blade II: Bannerlord](https://www.nexusmods.com/mountandblade2bannerlord/mods/15677)
credits Kenney's *Smoke particle assets*. HandBridge uses the independently
published [Smoke Particles](https://kenney.nl/assets/smoke-particles) and
[Particle Pack](https://kenney.nl/assets/particle-pack) by Kenney Vleugels,
both [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). No files
were extracted from the mod or an official game.

The ten PNGs in `particles/` are unmodified copies from the
[OpenGameArt mirror](https://github.com/zuujis-cc0/opengameart-kenney-2d-art).
Their original paths and uses are listed below. To restore the files, copy
the named PNGs into `particles/` without the source subdirectories.

| Source directory | PNG stems | In-app use |
| --- | --- | --- |
| [Smoke particle assets / PNG](https://github.com/zuujis-cc0/opengameart-kenney-2d-art/tree/main/smoke-particle-assets/smokeParticleAssets/PNG) | `White puff/whitePuff03`, `White puff/whitePuff14`, `Black smoke/blackSmoke10` | Drifting clone and summoning smoke, rising ash and shadow edges |
| Same as above | `Flash/flash01`, `Explosion/explosion04` | Flame ignition and fire impacts |
| [Particle Pack / PNG](https://github.com/zuujis-cc0/opengameart-kenney-2d-art/tree/main/particle-pack-80-sprites/kenney_particlePack/PNG) | `spark_01`, `spark_05`, `scorch_01`, `dirt_02`, `twirl_03` | Lightning, impact rays, ink spatters and vortices |

The loader uses luminance as opacity for the five monochrome sprites and
keeps the original alpha for the coloured smoke pack. Missing particles
are skipped independently. The animation timing is local to each cast.

## Motion sheets

These eight silent motion sheets are derived from standalone stock videos by
[Hitokage Production](https://hitokageproduction.com/stock/video). The author
permits commercial and noncommercial project use without mandatory attribution
and asks users not to resell the original material unchanged. See the linked
stock page for the author's terms. Hitokage Production created these effects
independently of the series.

| Sheet | Original video | In-app composition |
| --- | --- | --- |
| chidori.webp | [Organic Chidori (Raikiri)](https://hitokageproduction.com/files/stockVideos/chidoriOrganic.mp4) | Blue lightning with a hand-anchored luminous core |
| clone.webp | [Kage bunshin 2](https://hitokageproduction.com/files/stockVideos/kage2.mp4) | Two rising, mirrored smoke clouds and a timed reveal |
| summon.webp | [Kage bunshin](https://hitokageproduction.com/files/stockVideos/kage.mp4) | Vertical smoke combined with the summoning marks and a wider puff |
| fireball.webp | [Fireball animation](https://hitokageproduction.com/files/stockVideos/fireball.mp4) | Moving fireball with heat glow and a trailing shower of sparks |
| sparks.webp | [Sparks](https://hitokageproduction.com/files/stockVideos/sparks.mp4) | Fireball trail and rising embers |
| jet.webp | [Flamethrower](https://hitokageproduction.com/files/stockVideos/flamethrower.mp4) | Directional burst along the guide line |
| wall.webp | [Bonfire](https://hitokageproduction.com/files/stockVideos/bonfire.mp4) | A fan of time-offset flame plumes |
| rush.webp | [Horizontal dramatic anime lines](https://hitokageproduction.com/files/stockVideos/linesHorizontal.mp4) | Brief motion lines behind the shadow |

Each WebP stores 24 frames in a 6 × 4 grid with transparent margins. The
preparation step selects short ranges, crops the source, extracts the matte,
adjusts color and scales the frames. No audio or original video files are
included. The runtime only reads local sheets and has a vector fallback.

To regenerate, place the original MP4 files under their linked filenames in
one directory. From the repository root, use the project's Python interpreter
to run `python scripts/prepare_seal_effects.py <source-directory>`. The script
uses the existing OpenCV and NumPy dependencies. It does not download files.

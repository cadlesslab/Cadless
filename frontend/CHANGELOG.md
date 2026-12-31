# Changelog

## [2.4.2](https://github.com/cadlesslab/Cadless/compare/frontend-v2.4.1...frontend-v2.4.2) (2026-12-31)


### Fixes

* answer long node edits as jobs, list the parts of a version kept in solids, and publish a release's toolchain ([#250](https://github.com/cadlesslab/Cadless/issues/250)) ([6c7333a](https://github.com/cadlesslab/Cadless/commit/6c7333a8fda5d537d30361f9c50603f38906093c))
* make a burst of node edits on a build with one principal as it did, and stop no change that has begun to write ([#254](https://github.com/cadlesslab/Cadless/issues/254)) ([8d8154c](https://github.com/cadlesslab/Cadless/commit/8d8154c75d94d0828c0a53422568b3785fa5ef61))

## [2.4.1](https://github.com/cadlesslab/Cadless/compare/frontend-v2.4.0...frontend-v2.4.1) (2026-12-29)


### Fixes

* read code with less of the machine, and write a node edit's script in a tenth of a second ([#247](https://github.com/cadlesslab/Cadless/issues/247)) ([b070068](https://github.com/cadlesslab/Cadless/commit/b070068193dcf9b48e43f66d213283274d11549a))

## [2.4.0](https://github.com/cadlesslab/Cadless/compare/frontend-v2.3.0...frontend-v2.4.0) (2026-12-29)


### Features

* open kits of hundreds of recipes, and let one recipe hold 512 KiB ([#244](https://github.com/cadlesslab/Cadless/issues/244)) ([d43567b](https://github.com/cadlesslab/Cadless/commit/d43567bcf7cebc1d1159f6fe1a7bf7b43c3031c0))

## [2.3.0](https://github.com/cadlesslab/Cadless/compare/frontend-v2.2.0...frontend-v2.3.0) (2026-12-27)


### Features

* say how the order check ended, note parts that stand apart, pose a step, and answer a clarification as one form ([#239](https://github.com/cadlesslab/Cadless/issues/239)) ([569403b](https://github.com/cadlesslab/Cadless/commit/569403bd69b310b99bab0fb0c8d8e5410865c8fb))

## [2.2.0](https://github.com/cadlesslab/Cadless/compare/frontend-v2.1.0...frontend-v2.2.0) (2026-12-22)


### Features

* keep multi-part builds in their solids, download distinct parts, play nested motion in chapters ([#231](https://github.com/cadlesslab/Cadless/issues/231)) ([991cfe7](https://github.com/cadlesslab/Cadless/commit/991cfe7e4bfbb8076768c000a4e1de0286e0e2d1))

## [2.1.0](https://github.com/cadlesslab/Cadless/compare/frontend-v2.0.0...frontend-v2.1.0) (2026-12-21)


### Features

* keep each distinct solid once, and derive stl, obj and 3mf from the kept solids ([#226](https://github.com/cadlesslab/Cadless/issues/226)) ([acc68bd](https://github.com/cadlesslab/Cadless/commit/acc68bdd2cc021551f97794b4162b5069d8295c3))

## [2.0.0](https://github.com/cadlesslab/Cadless/compare/frontend-v1.8.0...frontend-v2.0.0) (2026-12-20)


### ⚠ BREAKING CHANGES

* POST /packages/import answers 202 with {"id", "state": "pending"} instead of 200 with the imported item. A client written for the old answer finds no item in it: the bundled frontend from before this change reports "Imported ." for an import that is still running. Read the outcome from GET /packages/import/{id}. The new frontend still accepts the old 200 answer, so deploy the frontend with or before the backend.

### Features

* import a format-2 package and draw a nested version as instances ([#225](https://github.com/cadlesslab/Cadless/issues/225)) ([51729d8](https://github.com/cadlesslab/Cadless/commit/51729d899bc51c8d2bd039e1015cef6d8dd1bbc3))
* print a kit that overflows one plate as several plates ([#217](https://github.com/cadlesslab/Cadless/issues/217)) ([9dfe182](https://github.com/cadlesslab/Cadless/commit/9dfe182feaa0b7d1f3f9663990d8d0c3f76159b8))
* run a package import as a job, off the request path ([#208](https://github.com/cadlesslab/Cadless/issues/208)) ([c2caec4](https://github.com/cadlesslab/Cadless/commit/c2caec4c0bd7b27aa6636775423f5d81efd03c91))

## [1.8.0](https://github.com/cadlesslab/Cadless/compare/frontend-v1.7.0...frontend-v1.8.0) (2026-12-10)


### Features

* browse the catalog by domain, then as one-line rows ([#166](https://github.com/cadlesslab/Cadless/issues/166)) ([4f43609](https://github.com/cadlesslab/Cadless/commit/4f436092ba990b08abb3bc0cb4c66f3242b0ec76))
* show a refused chat turn's sentence, and let a build offer a way out ([#152](https://github.com/cadlesslab/Cadless/issues/152)) ([0f5d2cd](https://github.com/cadlesslab/Cadless/commit/0f5d2cd955c141da7ed82ea486b4499f929109e6))


### Fixes

* count a model's parts from every format in the export panel and the catalog ([#159](https://github.com/cadlesslab/Cadless/issues/159)) ([cf46c81](https://github.com/cadlesslab/Cadless/commit/cf46c8103797c5e4efff610202dc23dc7347a512))
* show a copy an earlier release made of an unrebuilt import as a preview ([#161](https://github.com/cadlesslab/Cadless/issues/161)) ([fe075d2](https://github.com/cadlesslab/Cadless/commit/fe075d2efd8cc9b0066e3185653ea4dbcff17a1d))

## [1.7.0](https://github.com/cadlesslab/Cadless/compare/frontend-v1.6.1...frontend-v1.7.0) (2026-12-03)


### Features

* serve an item imported before rebuilds only as an unverified preview ([#139](https://github.com/cadlesslab/Cadless/issues/139)) ([e11f11e](https://github.com/cadlesslab/Cadless/commit/e11f11ee7649158901db0202ac8a1653074fe671))

## [1.6.1](https://github.com/cadlesslab/Cadless/compare/frontend-v1.6.0...frontend-v1.6.1) (2026-12-01)


### Fixes

* frame a model by what its turned repeated parts draw ([#127](https://github.com/cadlesslab/Cadless/issues/127)) ([5a18534](https://github.com/cadlesslab/Cadless/commit/5a18534fcd4bb2b3ec157b9a65b9df2b80b8147d))

## [1.6.0](https://github.com/cadlesslab/Cadless/compare/frontend-v1.5.1...frontend-v1.6.0) (2026-11-29)


### Features

* **viewer:** share welded geometry, list parts as a tree, and pick a part in the viewport ([#113](https://github.com/cadlesslab/Cadless/issues/113)) ([344dc29](https://github.com/cadlesslab/Cadless/commit/344dc29dd28015e1c4bf2e1b31e25bdb4487bf9e))

## [1.5.1](https://github.com/cadlesslab/Cadless/compare/frontend-v1.5.0...frontend-v1.5.1) (2026-11-28)


### Fixes

* hold every script to the code gate where it runs, and narrow what scripts can reach ([#98](https://github.com/cadlesslab/Cadless/issues/98)) ([aeb811b](https://github.com/cadlesslab/Cadless/commit/aeb811b589dc938d27ac76a84093270398b9fca6))
* keep a chat turn running when its page closes, and stop it on the server ([#109](https://github.com/cadlesslab/Cadless/issues/109)) ([824f5a3](https://github.com/cadlesslab/Cadless/commit/824f5a314489f326ce21047007e979d9795cb489))

## [1.5.0](https://github.com/cadlesslab/Cadless/compare/frontend-v1.4.0...frontend-v1.5.0) (2026-11-11)


### Features

* offer the chat's Forge and Assembly options on a build that requires identity ([#90](https://github.com/cadlesslab/Cadless/issues/90)) ([e611341](https://github.com/cadlesslab/Cadless/commit/e61134109d21b553233ba0c1df66c73b0d889fee))


### Fixes

* keep a kit's parts close while it plays apart, and the camera on the reader's view ([#91](https://github.com/cadlesslab/Cadless/issues/91)) ([34e3fb6](https://github.com/cadlesslab/Cadless/commit/34e3fb65b6127103ba17f573b5a1a301a51016d9))

## [1.4.0](https://github.com/cadlesslab/Cadless/compare/frontend-v1.3.2...frontend-v1.4.0) (2026-11-10)


### Features

* play a catalog kit's assembly from its baked motion, by steps and sub-assemblies ([#88](https://github.com/cadlesslab/Cadless/issues/88)) ([d39e823](https://github.com/cadlesslab/Cadless/commit/d39e8239d4947738ba1fc0542008343b1efcd372))

## [1.3.2](https://github.com/cadlesslab/Cadless/compare/frontend-v1.3.1...frontend-v1.3.2) (2026-11-02)


### Fixes

* start the Assembly option from the model a turn edits, and send chip answers through the composer ([#81](https://github.com/cadlesslab/Cadless/issues/81)) ([c245dbe](https://github.com/cadlesslab/Cadless/commit/c245dbe3ab612ece349f0beac010a2c907209bdd))

## [1.3.1](https://github.com/cadlesslab/Cadless/compare/frontend-v1.3.0...frontend-v1.3.1) (2026-10-26)


### Fixes

* offer the Assembly and Forge options only when the server acts on them ([#67](https://github.com/cadlesslab/Cadless/issues/67)) ([da0b955](https://github.com/cadlesslab/Cadless/commit/da0b955da6b0bbe681ef2d8af3e0f39272c355e3))

## [1.3.0](https://github.com/cadlesslab/Cadless/compare/frontend-v1.2.0...frontend-v1.3.0) (2026-10-23)


### Features

* measure every multi-part build and ask for placed, labelled parts ([#59](https://github.com/cadlesslab/Cadless/issues/59)) ([ef433b1](https://github.com/cadlesslab/Cadless/commit/ef433b1bd6ab69180eb8096de84e1ea5aa5acbe0))
* name the parts from the check to the viewer, and fix assembly names and units ([#65](https://github.com/cadlesslab/Cadless/issues/65)) ([80c9b21](https://github.com/cadlesslab/Cadless/commit/80c9b214613c4cf4e9313fb7d3756a894550790a))
* show the assembly check's findings in the chat ([#55](https://github.com/cadlesslab/Cadless/issues/55)) ([e2877e3](https://github.com/cadlesslab/Cadless/commit/e2877e32adffa45496a27fd351beda1c34988f30))


### Fixes

* measure and judge a parameter edit as a generated build is ([#66](https://github.com/cadlesslab/Cadless/issues/66)) ([8d0d58e](https://github.com/cadlesslab/Cadless/commit/8d0d58e4a245e4af3fe0cb4e295254467837d3ee))

## [1.2.0](https://github.com/cadlesslab/Cadless/compare/frontend-v1.1.0...frontend-v1.2.0) (2026-10-19)


### Features

* play an assembly apart and back together in the viewport ([#46](https://github.com/cadlesslab/Cadless/issues/46)) ([5ec014a](https://github.com/cadlesslab/Cadless/commit/5ec014adaf8664eb87fa94ef90ce324961b608b8))


### Fixes

* move each part far enough to clear its joint when an assembly comes apart ([#50](https://github.com/cadlesslab/Cadless/issues/50)) ([fafa3e5](https://github.com/cadlesslab/Cadless/commit/fafa3e57be8ec38900184b01f4ba9ed4fad9d62f))

## [1.1.0](https://github.com/cadlesslab/Cadless/compare/frontend-v1.0.0...frontend-v1.1.0) (2026-10-13)


### Features

* ask the model for an assembly, and write every part it makes ([#28](https://github.com/cadlesslab/Cadless/issues/28)) ([2b403a4](https://github.com/cadlesslab/Cadless/commit/2b403a401b8abd58da5cc824c81c6ed6fda59923))
* attach a reference image to a chat turn and build the shape it shows ([#22](https://github.com/cadlesslab/Cadless/issues/22)) ([1352cd1](https://github.com/cadlesslab/Cadless/commit/1352cd1704507223f36653a4d71aac5624d9851a))
* check that a multi-part build actually goes together, and refuse it when it does not ([#29](https://github.com/cadlesslab/Cadless/issues/29)) ([8c93da8](https://github.com/cadlesslab/Cadless/commit/8c93da8cbebb198075faf6721331218dbd22c347))
* give export its own place, and say things where they happened ([9f6348a](https://github.com/cadlesslab/Cadless/commit/9f6348aa081684e0b1ea277777e61ab34c335f67))
* keep the generated code out of the chat, behind a one-line status ([#40](https://github.com/cadlesslab/Cadless/issues/40)) ([81ddc66](https://github.com/cadlesslab/Cadless/commit/81ddc66770339ab803022659767525d48cc833ff))
* let a composed build add a control to the rail's bottom ([#7](https://github.com/cadlesslab/Cadless/issues/7)) ([2035531](https://github.com/cadlesslab/Cadless/commit/20355318ec73e32794fcbab07cb4c99cf2d1096c))
* let a panel shipped elsewhere build on this build's export UI ([#20](https://github.com/cadlesslab/Cadless/issues/20)) ([79b99f5](https://github.com/cadlesslab/Cadless/commit/79b99f5a365c17063494d9d801d75b2f3fd42891))
* let a version hold several files of one kind, and address each of them ([#26](https://github.com/cadlesslab/Cadless/issues/26)) ([cd41b81](https://github.com/cadlesslab/Cadless/commit/cd41b81b783fe1c06feede90cc445f7d099fad28))
* make the tool usable on a narrow screen, and give it the site's mark and a favicon ([#6](https://github.com/cadlesslab/Cadless/issues/6)) ([ec721f6](https://github.com/cadlesslab/Cadless/commit/ec721f6f622fdb1f43abc0ca904797eba66d7814))
* offer the printing each deployment can actually do ([#9](https://github.com/cadlesslab/Cadless/issues/9)) ([73148e1](https://github.com/cadlesslab/Cadless/commit/73148e10be2c754d81d1ecb0d22a4d2f4829adc0))
* offer to scale a model down instead of stopping at "it will not… ([b58db70](https://github.com/cadlesslab/Cadless/commit/b58db701ae71beea75d86407a03cc4150e95de6b))
* print a model to a 3D printer on the local network ([#8](https://github.com/cadlesslab/Cadless/issues/8)) ([5f1b775](https://github.com/cadlesslab/Cadless/commit/5f1b7751e1df463b2783887dd77f3a0c027ce756))
* print over USB from the browser, so a hosted deployment can reach a printer ([#11](https://github.com/cadlesslab/Cadless/issues/11)) ([7ea2822](https://github.com/cadlesslab/Cadless/commit/7ea28227dfb4ff6681875be696d27e86e21274b7))
* produce the assembly guide that says how the parts go together ([#30](https://github.com/cadlesslab/Cadless/issues/30)) ([bed69d0](https://github.com/cadlesslab/Cadless/commit/bed69d088f40da8e344f3113585008974c318dc4))
* publish a request-header seam for composed builds ([#5](https://github.com/cadlesslab/Cadless/issues/5)) ([0dd3b44](https://github.com/cadlesslab/Cadless/commit/0dd3b444cf4107156f88ea6d6cbe78aaabbb585e))
* say what a print will cost against what the machine has left ([0d860c4](https://github.com/cadlesslab/Cadless/commit/0d860c4dfe30a1a661324239502e743368566ac1))
* say why a model will not print, and slice for the printer in the room ([#12](https://github.com/cadlesslab/Cadless/issues/12)) ([4dd9158](https://github.com/cadlesslab/Cadless/commit/4dd91583a0781d7d7842e07f12c5168932301e1f))
* wake the render critique, give it four views, and report it in the chat ([#24](https://github.com/cadlesslab/Cadless/issues/24)) ([3351477](https://github.com/cadlesslab/Cadless/commit/33514771d9b3a975bea970474ea5a1a07ef6a479))


### Fixes

* draw every part of a multi-part version in the viewport ([#39](https://github.com/cadlesslab/Cadless/issues/39)) ([d48eb33](https://github.com/cadlesslab/Cadless/commit/d48eb33fc1e7166d8f9683d467a6519e5f51baad))
* give each message its own place, and stop pointing at a panel th… ([9f6348a](https://github.com/cadlesslab/Cadless/commit/9f6348aa081684e0b1ea277777e61ab34c335f67))
* let an anchored message reach its trigger, and stop offering an … ([9298770](https://github.com/cadlesslab/Cadless/commit/92987701943585da29c5efbac4475e708fd15ebe))
* show a round's four views as a 2x2 grid ([#25](https://github.com/cadlesslab/Cadless/issues/25)) ([cabc13d](https://github.com/cadlesslab/Cadless/commit/cabc13d4d3b4f49767209971203184233fbdd733))

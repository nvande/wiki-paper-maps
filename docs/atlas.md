# The clickable atlas

The clickable atlas for OpenMW: Tamriel > province > section or released part > region > town, in the manner of
World of Warcraft's map. What the cursor is over lights up, a click goes in, and the button in the bottom right corner leads out.
It needs [UI Toolkit](https://www.nexusmods.com/morrowind/mods/60303), and so OpenMW 0.51 or later.

    python build_atlas.py                       # from the pictures in images/satellite/
    python build_atlas.py --stand-in            # everything on made-up ground, offline
    python build_atlas.py --serve               # the testing page, at localhost:8017; also while a build is running
    python build_atlas.py --blank-towns         # blank sheets for a few towns until wikimap.py has made the real ones
    python build_atlas.py --no-overlay-places   # print the places that can't be clicked into the sheets
    python tests/test_viewer.py                 # needs `pip install lupa`

Single maps can be drawn without the rest, as PNG in `previews/atlas/`:

    python atlas.py zone Aanthirin
    python atlas.py province skyrim             # all of it, with thin cloud over what isn't released
    python atlas.py province skyrim --released  # the Reach
    python atlas.py continent
    python atlas.py zone "Shipal-Shin" --theme hlaalu --grid 5

Not tried in the game yet. The scripts have only run on the testing page and in the tests.

## The testing page

`test-page/index.html` runs the mod's own Lua (`core.lua`, `view.lua`, `player.lua`) in the browser. Only OpenMW and the
toolkit are imitated, by `viewer/web/shim.lua`. The imitation is strict: a widget property or event that OpenMW doesn't have is an
error in the page's log. With `--serve`, edit a script and reload the page to see it. It also has the screen size, GUI
scaling, the player's position, and an overlay of what can be clicked. The scene behind
the window is the picture in `images/test-page/`; without one it is plain black.

### While a build is running

A whole build takes long, but the page needn't wait for it. Leave `python build_atlas.py` running in one terminal and run
`python build_atlas.py --serve` in another. It shows every sheet drawn so far, with its highlights, clicks and towns; the others are
blank sheets saying "Still being drawn". When more are ready a button on the page shows them, and stays on the same map. The scripts
in `viewer/` can be edited meanwhile, as ever. Sheets from an earlier build are shown until they are drawn again, and counted at
the top of the page. The first start takes up to a minute, as the highlights are made then; they are kept in `build/draft`.

This works after a stopped build too. The mod in `output/` is only written by a build that has finished. `--serve` takes the options
of the last build, and only one build runs at a time.

What it can't show: the game's own font and window borders, texture filtering, controllers, other mods' keys, and speed.

## The website

https://nvande.github.io/wiki-paper-maps/ is the testing page, made to open fast:

    python publish.py            # the finished atlas, into build/site/

`publish.py` cuts every sheet and town map into tiles of 512 pixels, at each step from a small preview to the full picture, and puts
the signs and highlights of each map on one small picture, its pack. `Sharp` in `viewer/web/host.js` shows previews and packs first, and
then fetches the tiles that are in view, as sharp as the screen can show. After that it fetches the previews of the maps next door.
`python build_atlas.py --serve` shows a finished atlas from the same tiles, which it cuts into `build/site/` if they aren't there yet.
Only `test-page/`, and the page while a build is running, take their pictures whole. `python tests/test_publish.py` tests the cutting.

GitHub Pages serves the branch `gh-pages`, which holds the contents of `build/site/` and nothing else. To see the site beforehand:
`python -m http.server -d build/site`.

## In the game

`output/` is the same data directory that the town maps are in. Add it in the launcher, and switch on `UIToolkit.omwscripts` and `TamrielAtlas.omwscripts`.
**N** opens and closes it (changeable under Options > Scripts). It opens just as it was closed: the same map, zoom and spot, also after
loading a save or starting the game again. The very first time, or if that map isn't installed any more, it opens on the closest map that the player is on.
This is kept in OpenMW's player storage, not in the save, so all characters share it.

| | |
| --- | --- |
| Click | open the section, region or town |
| Back up, in the bottom right corner | one level out; not on the outermost map |
| Backspace, Back | the map before, as it was left |
| Drag, wheel | move, zoom |
| +, - and the track, on the left | zoom about the middle |

A right-click closes the menu in the game, so it leads one level out on the testing page only.
`way_up` and `zoom_parts` in `build_atlas.py` draw the button and the zoom. `python build_atlas.py --page` is enough after a change to them.

## Separate downloads

    python bundle.py             # from the finished atlas in output/, into build/downloads/

Not everyone plays with everything, so the mod is also given out in parts: the base game with its expansions, Tamriel Rebuilt, Project
Cyrodiil, and Skyrim: Home of the Nords. The base file has the scripts and the data of the whole atlas. `split.lua` in it says what belongs to
which part, and `parts.lua` takes out what isn't installed: its maps, its towns on other maps, and the land that would lead there. It knows a part by
`textures/TamrielAtlas/parts/<part>.txt`. Without a `split.lua`, as in `output/`, the atlas is whole.

Morrowind's and Vvardenfell's sheets have bare paper where the names of Tamriel Rebuilt's towns go, so for those without it `bundle.py` draws both again
without the gaps (`without`), and keeps them in `build/alone`. All parts belong to one build: don't mix them.

## Building

`build_atlas.py` draws the sheets with `atlas.py` and keeps them in `build/sheets` (`build/sheets-stand-in` for `--stand-in`). A sheet is drawn again when its satellite
picture, its planning map, its file in `data/`, the drawing code or the options change; everything else is reused. `--redraw west aanthirin`
forces some, `--redraw` all. `images/README.md` says how to replace a satellite picture.

- **Town maps:** those of the pack "UESP Paper Maps" are linked by name to the towns on the sheets, if `wikimap.py` has made it.
  `--pack NAME` takes another one. A town with several maps gets Previous and Next.
- **Places** are kept out of the sheets, sign and name. All of them lie on top as pieces. Those with a map
  of their own grow and turn gold under the cursor. The others are black and white, half transparent (`FAINT` in `view.lua`) and stay as they are; a click on one goes to the land under it. Names of lands and waters, and the legend,
  stay in the sheet. `--no-overlay-places` prints the places that have no map into the sheet instead. Switching draws no sheet again.
- **Dots:** on Tamriel's sheet every settlement is a dot, and a click on one goes to the province under it. Those with a map of their own further in
  are in full colour; the others are black and white and half transparent, also when the map belongs to a download that isn't installed.
  All other sheets have the settlements' signs. `finish` in `atlas.py` decides it.
- **Signs of settlements** are in `settlements.py`: a city, town, village and hamlet for each of the nine provinces, drawn after its
  buildings, and a sign of its own for each great city (`GREAT` there). Haafingar, as Project Tamriel's plan calls it, has Solitude's.
  Mournhold has Almalexia's until the rest of the city is built; the sets of the six provinces without a sheet until they have one.
- **Mournhold** stands apart from the mainland in the game and isn't on the interactive map, so `places` in `data/morrowind.json` gives it a place. It is where Tamriel
  Rebuilt's concept map has Almalexia.
- **The key** of a sheet is laid on the clouds if a bank is wide enough, as nothing is lost there, and else where it hides least. It keeps
  off the compass, whose lines pass under it. `legend` in `atlas.py` decides it.
- **Regions** need their wiki pages, to know which places belong to them. Those that can't be read are left out and named.
  Until exact borders exist, a region's land is whatever lies nearest to its places.
- **Tamriel** is put together from the pictures of the provinces and their planning maps, so it needs at least two of them (or
  `--tiles`). With only Morrowind's the atlas starts at Morrowind.
- **All of Tamriel's land** is drawn from the picture in `images/satellite/tamriel/`, with the provinces' own pictures laid over what is
  built and thin cloud over the rest. A thick bank of cloud lies on the open ocean all round, as on the other maps; `charted` in
  `atlas.py` says how far it keeps from the coasts, towns and names. The provinces light up to their borders. Without that picture the sheet ends where the
  provinces' pictures and planning maps do.
- **Skyrim and Cyrodiil** show the whole province if there is a planning map for it. What is released lights up on it and opens
  a map of its own: the Reach and the Kingdom of Anvil. `--released` leaves the planning maps out, and those two hang straight from Tamriel.
- **`data/morrowind.json`** holds the borders of Morrowind's four sections, in game cells. The highlights, the click areas and
  the dotted lines on the sheets are all made from it, so they always agree. Region names and roads of the other two are in
  `data/cyrodiil.json` and `data/skyrim.json`; everything about their unreleased parts is under `whole` there.

## How it works

No place is part of the sheet, unless `--no-overlay-places` prints those without a map of their own. `build_atlas.py` has every sheet drawn twice, with and without the places, and
takes the signs and names off it. They are kept as they were drawn, in one even tone measured on the sheet (`toned`), so no stain or fold is on them. They lie on the map as a separate picture (`<sheet>_at_<town>.dds`), and under the cursor
that picture grows and gives way to a lit one (`..._lit.dds`). The name can be clicked as well as the sign. `lifted` in `build_atlas.py`
makes both pictures; `GROW` and `MOST` in `view.lua` say how much a town grows.

Each area has a DDS of its own: its shape in pale gold with a glowing edge, cropped to size and faded in over the sheet.
OpenMW only knows rectangles under the cursor, so `core.lua` looks up who owns the spot in a grid of four squares to a cell, which
`build_atlas.py` writes to `data.lua`. Towns come before the land they stand on. One clear widget over the map takes all mouse events;
with handlers on the towns themselves, a drag that began on one would never move the map.

## Files

| Kept by hand | |
| --- | --- |
| `images/satellite/<province>/` | the ground the maps are drawn from |
| `images/plans/<province>/` | the planning maps, for what isn't released |
| `data/<province>.json` | where that picture lies on the grid; borders, names and roads |
| `data/tamriel.json` | the same for the whole continent: cities, borders, ranges and woods outside the three provinces |
| `data/globe.json` | the provinces' outlines, for the globe in Tamriel's title and the areas that light up on its map |
| `atlas.py`, `masthead.py` | draw the maps, their grand titles and the clouds |
| `settlements.py` | draws the signs of cities, towns, villages and hamlets, province by province |
| `build_atlas.py` | puts the atlas together |
| `viewer/mod/` | the scripts, as they go into the game |
| `viewer/web/` | the testing page and the imitation of OpenMW |
| `publish.py` | makes the website |
| `data/sample-places.json`, `standin.py` | real places and made-up ground, for `--stand-in` and the tests |

| Made by the scripts, safe to delete | |
| --- | --- |
| `output/` | the mod: the atlas and the town maps |
| `previews/atlas/` | PNG copies of the sheets |
| `test-page/` | the testing page |
| `build/` | finished sheets, so that only what changed is drawn again |

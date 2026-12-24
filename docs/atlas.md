# The clickable atlas

The clickable atlas for OpenMW: Tamriel > province > section or released part > region > town, in the manner of
World of Warcraft's map. What the cursor is over lights up, a click goes in, and Back or a right-click leads out.
It needs [UI Toolkit](https://www.nexusmods.com/morrowind/mods/60303), and so OpenMW 0.51 or later.

    python build_atlas.py                       # from the pictures in images/satellite/
    python build_atlas.py --stand-in            # everything on made-up ground, offline
    python build_atlas.py --serve               # the testing page, at localhost:8017
    python build_atlas.py --blank-towns         # blank sheets for a few towns until wikimap.py has made the real ones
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

What it can't show: the game's own font and window borders, texture filtering, controllers, other mods' keys, and speed.

## In the game

`output/` is the same data directory that the town maps are in. Add it in the launcher, and switch on `UIToolkit.omwscripts` and `TamrielAtlas.omwscripts`.
**N** opens and closes it (changeable under Options > Scripts). It opens on the closest map that the player is on.

| | |
| --- | --- |
| Click | open the section, region or town |
| Right-click | one level out |
| Backspace, Back | the map before, as it was left |
| Drag, wheel | move, zoom |

## Building

`build_atlas.py` draws the sheets with `atlas.py` and keeps them in `build/sheets`. A sheet is drawn again when its satellite
picture, its planning map, its file in `data/`, the drawing code or the options change; everything else is reused. `--redraw west aanthirin`
forces some, `--redraw` all. `images/README.md` says how to replace a satellite picture.

- **Town maps:** those of the pack "UESP Paper Maps" are linked by name to the towns on the sheets, if `wikimap.py` has made it.
  `--pack NAME` takes another one. A town with several maps gets Previous and Next.
- **Regions** need their wiki pages, to know which places belong to them. Those that can't be read are left out and named.
  Until exact borders exist, a region's land is whatever lies nearest to its places.
- **Tamriel** is put together from the pictures of the provinces and their planning maps, so it needs at least two of them (or
  `--tiles`). With only Morrowind's the atlas starts at Morrowind.
- **Skyrim and Cyrodiil** show the whole province if there is a planning map for it. What is released lights up on it and opens
  a map of its own: the Reach and the Kingdom of Anvil. `--released` leaves the planning maps out, and those two hang straight from Tamriel.
- **`data/morrowind.json`** holds the borders of Morrowind's four sections, in game cells. The highlights, the click areas and
  the dotted lines on the sheets are all made from it, so they always agree. Region names and roads of the other two are in
  `data/cyrodiil.json` and `data/skyrim.json`; everything about their unreleased parts is under `whole` there.

## How it works

A town with a map of its own isn't part of the sheet. `build_atlas.py` has every sheet drawn twice, with and without the places, and cuts
the sign and name out of the difference. They lie on the map as a separate picture (`<sheet>_at_<town>.dds`), and under the cursor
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
| `atlas.py`, `masthead.py` | draw the maps, their grand titles and the clouds |
| `build_atlas.py` | puts the atlas together |
| `viewer/mod/` | the scripts, as they go into the game |
| `viewer/web/` | the testing page and the imitation of OpenMW |
| `data/sample-places.json`, `standin.py` | real places and made-up ground, for `--stand-in` and the tests |

| Made by the scripts, safe to delete | |
| --- | --- |
| `output/` | the mod: the atlas and the town maps |
| `previews/atlas/` | PNG copies of the sheets |
| `test-page/` | the testing page |
| `build/` | finished sheets, so that only what changed is drawn again |

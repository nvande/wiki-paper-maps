# The atlas: how its maps are drawn, and what is still open

Background to `atlas.py`. How to use it is in `atlas.md`.

## What has and hasn't been tried

The machine this was written on can't download from UESP (its Cloudflare check refuses scripts there). So far:

- **Real ground works.** Morrowind, Aanthirin, the Kingdom of Anvil and the Reach have been drawn from UESP's own full
  maps of the game cells, the satellite pictures, with real places.
- **Checked against UESP's own data:** the world bounds, the place names, coordinates and icon numbers, and the
  region page format.
- **Checked by test:** joining tiles, turning coordinates into pixels (zooms 1 to 7; all three worlds up to 4),
  finding the sea, picking a region's places, names that never overlap, and leaving `wikimap.py` as it was.
- **Run against the versions of `wikimap.py`, `weather.py` and `themes.py` of 23 December, 17:45 UTC.**
- **Not tried: a single real tile.** The address in `TILES` was put together from the map's source code and its
  world list. The continent has only been drawn on invented ground, and says so in red.
  UESP may refuse the script on your machine too.

## What the real picture showed

- **Unbuilt land is flat brown** (RGB 65, 62, 55), not black and not sea. Built or not is decided cell by cell.
- **`wikimap.py`'s water finder sees no sea at all in it.** The sea is as dark as the ashlands and not bluer than the
  land. `murky_sea` goes by dark, slightly green and smooth instead. 164 of 169 places come out on land. The other
  five come out in water and still need a look: Gol Mok, Khuul, Sulfurwatch Keep, Dreynim and Idaverrano.
- **Rivers are the weak spot.** The big ones are whole. Narrow ones come out in pieces or as separate ponds, such as
  the side channels west of the Thirr and the river to Narsis.
- **The ground colour is worth keeping.** Laid on thin, it shows ash, forest and the red south at a glance.
- **The picture's scale** is 65 pixels to a cell at full width (5000). The test used a copy 2180 wide, so 28.
  Enough for a province. A zone's coast is soft at that size, and the full picture or tiles would sharpen it.
- **Project Cyrodiil's picture** (`PC3-map-Cell_Export_Release.jpg`) is 32 x 21 cells exactly, from cell -139,-37 at its
  top left. It fills what isn't built with a smooth blend, and its sea is easy to tell from land (`from_colovia`).
  Ponds and the bridged river are only taken as water where the in-game map has them (`PONDS`).
- **Home of the Nords' picture** (`SHOTN-map-Cell_Export_Release.jpg`) is 23 x 22 cells exactly, from cell -120,22 at its
  top left. Unbuilt ground is flat grey (64, 64, 64). The river is only part easy to find, so its broken stretches
  are filled along a line traced by hand (`KARTH`, `TARNS` in `from_reach`).

## The approach

**1. Source: the projects' full pictures of their cells, one to a province** (`images/satellite/`). The region pictures on the
wiki are mostly 500 to 700 pixels wide with outlines already drawn on them, and the other province ones have lettering. The
interactive map's tiles (`--tiles`) also have clean ground, at up to 512 pixels to a cell, but remain untried.

**2. One grid for everything.** Tamriel Rebuilt, Project Cyrodiil and Home of the Nords are three tile sets, but
they share the game's coordinates: 8192 units to a cell, 128 cells to a square. They join exactly, with no
fitting by eye. A zone and the continent are the same operation with a different block of cells.

| Map | Cells | Zoom | Tiles | First download |
| --- | --- | --- | --- | --- |
| Aanthirin | 21 x 27 | 6 | 154 | about 6 min |
| Morrowind | 83 x 95 | 4 | 156 | about 6 min |
| All three | 194 x 122 | 3 | 141 | about 5 min |

The zoom follows the sheet size, so a continent costs no more than a zone. Times are the existing two second pause
between requests. After that it is all in `.wikicache`.

**3. Redraw, don't shrink.** The town style traces every edge. From this far off that is only texture, so the coast
is kept, the land goes quieter, and signs take over: hills where the ground is broken, trees where it is green,
and a small drawing for each kind of place. Broken and green are read off the picture, as it holds no heights.

**4. Places from the map's database.** It gives a position, a kind and the zoom at which each place appears. That
zoom doubles as importance, so one number (`--detail`) sets how much is shown. Names go to the quietest of eight
spots round their sign, important ones first. What doesn't fit is listed in the log.

**5. A zone's outline from its wiki page.** The wiki has no outline as data. A region's page links to its places on
the map, so land goes with whichever place is nearest. That makes a believable border, not the exact one.

**6. Clouds over what isn't built.** They cover every gap on zone, province and continent sheets, keep off signs and
names, and pale with distance from the coast. The compass and fillers sit on top. `--no-clouds` leaves bare paper.

**7. A grand title for each main map.** They are drawn in `masthead.py` (`SCENES`), as wide as the sheet, and the map is
lettered to match. Any `--header` other than `auto` brings back an ordinary title.

| Command | Title | Scene | Lettering |
| --- | --- | --- | --- |
| `province morrowind` | Morrowind | Red Mountain, two moons, fungi, insect shell | Pelagiad |
| `province cyrodiil` | Cyrodiil | the capital on its lake, columns, laurel, war galleys | Kingthings Petrock |
| `province skyrim` | Skyrim | the great mountain, longhalls, longships, mammoths, a dragon | Balgruf |
| `province cyrodiil --released` | Kingdom of Anvil | a harbour town at sunset, sea-horses, rope and pearls | Kingthings Petrock |
| `province skyrim --released` | The Reach | a hold on its mesa under the northern lights, stags, ram's horns, knotwork | Balgruf |

**8. The Kingdom of Anvil.** All that Project Cyrodiil has built so far, so it is drawn as closely as a zone, with every
place and a legend, in the project's own Anvil theme. The Gold Road and the names of lands and seas are in
`data/cyrodiil.json`, taken from the in-game map and UESP's region map.

**9. Morrowind in four sections** (24 December, built, not yet tried in the game). In the clickable
atlas each section lights up under the cursor and opens a map of its own. The borders are in `data/morrowind.json`. They
are meant to follow whole regions, but were drawn by hand round the places until exact region borders are found.

| Section | Regions |
| --- | --- |
| Solstheim | all of it |
| Vvardenfell | all of it |
| West mainland | Aanthirin, Orethan Fields, Roth Roryn, Armun Ashlands, Velothi Mountains, Coronati Basin, Othreleth Woods, Shipal-Shin, Saros Archipelago |
| East mainland | Telvanni Isles, Dagon Urul, Sunad Mora, Molag Ruhn, Boethiah's Spine, Mephalan Vales, Sundered Scar, Lan Orethan, Sacred Lands, Nedothril |

Aanthirin and Orethan Fields are in the west although the wiki puts them in the Mournhold District with the east.
House Indoril's quests from Nanaav and Roa Dyr run back and forth between those two, and Hlaalu's reach into Aanthirin.
Gorne goes east by its position; its region still needs checking. Going by the sample places, the west spans about
44 x 44 cells and the east 32 x 58, before margins.

**10. The Reach.** What Home of the Nords has released, in the project's own Reach theme. This land is cliffs, mesas and
woods, so those are drawn from the picture itself: `Chart.rocks` cuts bare rock in hachures that run downhill, and
`Chart.forest` plants firs where the forest is. Roads and region names are in `data/skyrim.json`. The names' positions
are set by eye, as UESP doesn't give the regions' borders.

**11. Whole provinces under broken cloud.** Project Tamriel's planning maps give the shape, rivers, lakes and, round the
Imperial City, the streets. They have 40 pixels to a cell on the same grid. The released part still comes from the satellite
picture. Clouds cover 56% of the rest (`Chart.cloudiness`), are see-through, and keep off towns, city streets and named peaks.

- Cyrodiil's map is washed with a colour for each realm. Water is always the same step darker than the land, whatever the
  colour, so each cell's own two shades tell them apart (`claimed_plan`). A few squares under icons are put right by hand
  (`sea` and `land` under `plan` in `data/cyrodiil.json`). Its shores and the satellite picture's agree over 96% of the Gold Coast.
- Towns, roads and borders follow the planning maps. Mountains, woods and land colours were set by eye, so they show the
  character of a region, not exact ground.
- The planning maps are plans: names and sites may change before release.

**12. Tamriel.** The two planning maps and Morrowind's satellite picture meet edge to edge on the one grid. Where two overlap,
the border between Skyrim and Cyrodiil decides. Thin cloud lies over what is planned, thick cloud over what nobody has mapped.

## How it hangs together with wikimap.py

`compose` in `wikimap.py` draws the sheet: paper, frame, header, compass, fillers and weathering are used as they are. That file
wasn't changed for the atlas. `hooked` in `atlas.py` swaps seven of its functions while a sheet is drawn and puts them back, which
`test_hooks` checks. So nothing here can alter a town map, but renaming one of these in `wikimap.py` breaks the atlas:
`find_water`, `draw_plate`, `grand_place`, `empty_parts`, `showpiece`, `draw_header`, `choose_fillers`. `build_atlas.py` also
listens in on `resolution`.

## Open questions

1. **Do the tiles look like the picture?** Unbuilt land and water should be the same, as both come from the game, but
   the light may differ. `find_sea` is still what tiles use. `murky_sea` is ready to replace it.
2. **Narrow rivers.** Drawing them by hand once as lines, kept in a small file, may beat any better finder.
3. **How exact must zone borders be?** `TR3-map-Regions.jpg` may give exact ones. Every version's size fits 40 pixels
   to a cell plus one, which suggests a cell-by-cell export. That is a guess until the picture is measured.
4. **Reading size in the game.** On a 1080 line screen the smallest names on a tall zone sheet come to about 7 pixels
   before zooming. Fewer places, larger lettering or two sheets for a big zone would each help.
5. **Kingthings Petrock's terms.** The file says "All Rights Reserved" and carries no licence. One font site lists it as
   freeware for non-commercial use. Check before shipping the file itself with the tool.
6. **Licence.** Check that the tiles are under the same terms as the wiki's pictures before sharing a pack.

Memory: a 4096 x 6004 sheet (`--max-size 8192`) peaked at 5.7 GB. The usual size needs far less.

## Fonts

The grand titles need `Pelagiad.ttf`, `Balgruf.ttf` and `BalgrufItalic.ttf` in `fonts/`, and `KingthingsPetrock.ttf`, which has
to be added by hand (see Licences in the main README). Uncial Antiqua stands in for it.

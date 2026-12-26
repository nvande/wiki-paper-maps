# wiki-paper-maps

Turns UESP's location maps for Morrowind, Tamriel Rebuilt, Project Cyrodiil and Skyrim: Home of the
Nords into aged paper maps, packaged for Wayfarer's Atlas (OpenMW) or Map and Compass (MWSE). It also draws
maps of regions, provinces and Tamriel, and joins them all into a clickable atlas for OpenMW.

| | Command | More about it |
| --- | --- | --- |
| Town maps | `python wikimap.py "Bal Foyen"` | below |
| Region, province and continent maps | `python atlas.py province morrowind` | `docs/atlas.md` |
| The clickable atlas and its testing page | `python build_atlas.py` | `docs/atlas.md` |
| The website | `python publish.py` | `docs/atlas.md` |

## Folders

| | |
| --- | --- |
| `images/` | every picture that goes in by hand, the satellite pictures and planning maps first of all; see `images/README.md` |
| `data/` | what is known of each province: where its picture lies, borders, names and roads |
| `fonts/`, `keys/`, `markers/`, `crests/` | lettering, and fixes for single towns |
| `viewer/` | the atlas's scripts for the game, and its testing page |
| `docs/`, `tests/` | |
| `output/` | the finished mod, town maps and atlas together |
| `previews/`, `test-page/`, `build/` | made by the scripts; safe to delete |

## Setup

Python 3.8+:

    pip install -r requirements.txt

Tesseract is only needed for `--redraw-numbers`.

## Town maps

    python wikimap.py "Bal Foyen"
    python wikimap.py "Bal Foyen" Teyn "Old Ebonheart" --pack "TR Town Maps"
    python wikimap.py Anvil
    python wikimap.py --all
    python wikimap.py --all --province morrowind

- `output/Wayfarers Atlas Maps/<pack>/` - DDS textures, `maps.lua`, `CREDITS.txt`
- `previews/` - PNG copies to look at
- `markers/<Town>.editor.html` - marker editor

Add `output` as a data directory in the OpenMW launcher. Later runs with the
same `--pack` add to the pack.

`--all` goes through the settlements on all four wiki Places pages, and those of the two expansions, and makes every one that
has a keyed map: Tamriel Rebuilt down to outposts (Tier VII), the base game with its forts,
strongholds and Ashlander camps, Tribunal's Mournhold, Bloodmoon's towns on Solstheim, and Cyrodiil and Skyrim with their forts and camps. Those without are listed at
the end. It can be stopped at any time: `--all --missing` only makes what isn't in the pack.
A download that times out or breaks off is tried three times before the town is given up.

Names are looked up everywhere; spelling is forgiving, so `Aldruhn` works. `--province`
looks in one place only: `rebuilt` (Tamriel Rebuilt), `morrowind` (the base game),
`tribunal`, `bloodmoon`, `cyrodiil` or `skyrim`. A city whose quarters have pages of their own is made in one go, all in the
city's style: Anvil with its quarters, Mournhold with its districts, and Vivec with every canton that has a keyed map. A
quarter can also be asked for by itself: `python wikimap.py "Garden Quarter"`.

The script checks each page for numbers layered over the map with HTML. If it
finds them (Narsis), it draws them. If not (Bal Foyen), the numbers are already
part of the image, so nothing is added and the originals are re-inked in place.
They can be any one colour, set off by lightness or only by hue: the script tries every colour that could be
the map's lettering and keeps the one whose shapes read most like the key's numbers. Any it can't find are
named in the log.
A map with icons over it but no numbers (some of Skyrim's
villages) gets numbers in their place, and a key made from the icons' names.
`--redraw-numbers` replaces built-in numbers with drawn markers instead.

A town shown as several views with one shared key (Port Telvannis) becomes one sheet
with a frame for each view. `--separate` makes one map per picture instead. For
offline use, repeat `--image` once per view.

Very short maps (10 entries or fewer) share a sheet with the town's next smallest map,
up to 60 entries. Each view keeps its own key section and colour, with its name lettered on the map. The
limits are `SMALL` and `FULL` in `wikimap.py`; `--separate` turns this off too.

Maps of sewers, catacombs, crypts, tunnels and the like are skipped, going by the
file name or the heading above the map. `--include-underground` keeps them.

## Layout

The script tries thousands of arrangements (key beside the map, above it, or
split between the two at section headings) and keeps the one that needs the
least zooming on the target screen. The resolution then follows from the
lettering size and how tightly the markers are packed. 

A map without a key (a city's overview, such as Anvil's) is laid out as a showpiece instead: the
picture as large as it will go, the title centred above it, and a big compass over the map near a corner, with faint
sailing lines running out from it. The compass looks for open water or bare ground, away from buildings, piers and boats.
It may run off the side or foot of the map, but its north always shows. Each alignment has its own compass (`GRAND` in
`compasses.py`); small towns get a pen-drawn one. A metropolis has its seal
above the map, to the right of the title.

## Themes

The style comes from the "Alignment" on the wiki page.

| Alignment | Paper | Frame | Compass |
| --- | --- | --- | --- |
| House Hlaalu | golden ledger | coins | milled coin |
| House Redoran | coarse red-brown cloth | shell plates | spears on a shield |
| House Telvanni | ringed fungal sheet | vine and spores | curling tendrils |
| House Indoril | pale vellum, blue ink | overlapping feathers | sunburst |
| Tribunal Temple | ashen vellum | pointed arches | linked rings and flame |
| Imperial | white laid paper | meander | surveyor's rose |
| House Dres | grey papyrus | thorns and grain | sickles and barbs |
| Ashlanders | stitched hide | zigzag | hand-painted sun |
| Kingdom of Anvil | sea-washed vellum | running wave | portolan rose |
| West Navy | sailcloth and ledger | laid rope | ship's wheel |
| Kingdom of Kvatch | warm parchment | spear heads | shield and spears |
| Kingdom of Sutch | pale laid paper | stepped masonry | crossed squares |
| Kingdom of the Reach | grey laid paper | plaited strands | ring of standing stones |
| Nord clans | hide and coarse weave | axe heads | painted round shield |
| Reachmen | smoked hide | carved spirals | stone circle |
| Republic of Dragonstar, Crowns | fine vellum | star lattice | tilework rosette |
| None or blank | parchment | chequered | classic rose |

`--theme NAME` forces one: plain, hlaalu, redoran, telvanni, indoril, temple,
imperial, dres, ashlander, anvil, navy, kvatch, sutch, reach, nord,
reachmen or dragonstar. Colours, fonts, papers and
stains are at the bottom of `themes.py`, or in `colovia.py` for Cyrodiil's and
`skyrim.py` for Skyrim's. Dragonstar is split between two rulers; its map follows the first one named,
the Kingdom of the Reach, unless `--theme dragonstar` is given.

Every city, down to Tier IV, also has an accent colour of its own for its frame, compass,
header ornament and key numbers (`CITY_COLOURS` in `themes.py`). A city that isn't listed gets one picked by its
name. Towns and anything smaller keep to their alignment's colours.

When a key has several sections, each gets its own colour from the theme
(`SECTIONS` in `themes.py`), shared by its markers, numbers and heading. Numbers
built into a map image can't be recoloured, so those keys stay in one colour.

A key of more than 20 entries without sections changes colour every 10 entries instead, again only where
the numbers are drawn by the script (`LONG_KEY` and `BAND` in `wikimap.py`). When a key needs more colours than
the theme has, the rest come from `SPARE` in `themes.py`, the ones least like those already used first.

Official maps fill their markers with the colour, 30% less vivid than in the key (`FILL_COLOUR` in
`wikimap.py`). Hand-drawn ones have only the outline and number in it,
over bare paper.

The wiki's settlement tiers (Tamriel_Rebuilt:Places) set how fine a map is:

- Tier II, metropolises: the full treatment plus a wax seal, with its own shape, rim and
  hangings for each alignment (`SEALS` in `themes.py`).
- Tier III, large cities: the full treatment.
- The other lists have no tiers, so their headings are matched to these (`KINDS` in
  `wikimap.py`). Vivec, Anvil and Karthwasten count as Tier II and Vvardenfell's towns as III; all else,
  Dragonstar and Cyrodiil's towns included, is IV or below.
- Tier IV and below, and anything unlisted: a cheap hand-drawn copy. No frame, seal or
  watermark, edges that fade out, a pen-sketched compass, and handwriting.

`--style official` or `--style rustic` forces one. `TIERS` in `wikimap.py` is used when
the wiki's list can't be read; `HANDS` in `themes.py` sets the handwriting.

Surface, folds, age, stains and torn edges are chosen from the theme's own set,
seeded on the place name: the same place always comes out the same. When a town has
several maps they all share these choices, and only the stains and folds differ. `--seed N`
gives another variation.

## Weathering

The page's Region decides how the finished map has aged: the sheet and its banner each
get a last pass of their own, and the wax seal is placed afterwards, untouched. Sun, rain, fog,
ash and snow follow the region's weather table on the wiki; the colour of its dirt and
marks such as scorching, leaf prints, moss, salt and sulphur come from its description.
`REGIONS` in `weather.py` lists them all. A region that isn't there is read from its own
page, and a map with no known region just gets ordinary wear.

`--weathering 0.5` is gentler, `2` is harsher and `0` turns it off. `--region NAME` ages a
map as if it came from somewhere else.

## Headers and banners

The title is set out in a design picked by the town's name and shared by all of its maps.
Each alignment has its own set to pick from, after the real cultures behind it. The sets are
`POOLS` at the end of `headers.py`, with the drawings above them.

| Alignment | Drawn from | Official maps | Small towns |
| --- | --- | --- | --- |
| None | European printed atlases | strapwork, ribbon, parchment, flourish, initial | plain, underlined, overline, ledger, stacked, winged |
| Imperial | Rome | portal, wreath, tablet, strapwork | sprig, ledger, winged, underlined |
| House Hlaalu | Venice, Moorish and clay-walled towns | ogee, horseshoe, ribbon, initial | arches, ledger, winged, steps |
| House Redoran | Japan of the samurai | kabuto, gable, parchment | brush, overline, stacked |
| House Telvanni | Art Nouveau | whiplash, flourish, initial | spores, winged, plain |
| House Indoril | India, Near Eastern winged suns | torana, winged, tablet | lotus, overline, winged |
| Tribunal Temple | Mesopotamia, India | ziggurat, torana, winged | steps, lotus, underlined |
| House Dres | Egypt, Babylon | pylon, ziggurat, tablet | lotus, steps, sprig |
| Ashlanders | steppe nomads, Assyria | felt, hide, winged | horns, stitches, steps |
| Kingdom of Anvil | Mediterranean ports, sea charts | nautical, ogee, wreath, strapwork | waves, arches, sprig, winged |
| West Navy | sea charts | nautical, tablet, ribbon | waves, ledger, underlined |
| Kingdom of Kvatch | Rome turned medieval | castle, wreath, ribbon, portal | sprig, stacked, underlined |
| Kingdom of Sutch | medieval castles | castle, tablet, strapwork, parchment | steps, ledger, overline |
| Kingdom of the Reach | Norse over Celtic stone | stave, runestone, knotwork, castle | runes, plait, underlined |
| Nord clans | Norse | runestone, stave, ringchain, hide | runes, serpent, plait, stitches |
| Reachmen | Celts and Picts | knotwork, torc, hide | spirals, plait, stitches |
| Republic of Dragonstar | Moorish Spain and Morocco | horseshoe, sura, flourish | stars, arches, winged |

Official headers are engraved and hand-coloured in the alignment's colours; small towns get a few
strokes of the pen. The runes and picture writing are made up and say nothing.
`--header NAME` forces any design of the right kind. The region is always above the town's name,
in the region's own colour; a district goes with the name, in the same colour as that.

A region's colour follows from its weather and description (`region_colour` in `weather.py`): ash and fire lean
to violet and red, forests to green, rain and sea to blue, dry sun to ochre. A region that isn't in `REGIONS` gets
one from its wiki page, or failing that from the words in its name.

The page's banner lies on top of the sheet, near the top corner on the title's side, and
sticks out over the top edge (`OVERHANG` and `INSET` in `wikimap.py`). It keeps its own
colours on every map. A plain rectangular picture is given torn edges. It hangs straight on official maps and slightly askew on cheap ones.

## Fillers

Pictures for the empty parts of a map, engraved and coloured like the headers: 108 for official maps
and 36 quill sketches for small towns.

A map gets up to three, and only where a whole picture fits over open water or bare ground, clear of buildings,
rocks, shores, numbers, names and the compass. A second or third needs more room than the first, so most
crowded towns get none. Neither does a map whose built-in numbers couldn't be found. The choice and the place are
seeded on the map's name, so they are the same every time; `--seed N` gives others. `--fillers 1` allows fewer
and `--fillers 0` none. The rules are in `empty_parts` and `choose_fillers` in `wikimap.py`.

- `fillers.py`: sea beasts, ships, skies and landmarks after real maps and the cultures in the table
  above. `SOURCES` says what each one follows.
- `bestiary.py`: new creatures and landmarks for each alignment, with some from folklore and nature.
  `NOTES` has a line about each engraved one. Importing it adds them to the lists in `fillers.py`.

`POOLS` in `fillers.py` says which alignment uses which, and `place(name)` whether a drawing belongs on
`sea`, `land` or in the `sky` (over anything empty). `engraved(name, theme)` and `sketched(name, theme)` return
one on a clear ground. `python fillers.py` saves every one, in the colours of each alignment that uses it, to
`fillers/official/` and `fillers/small towns/`; it takes a few minutes.

## Crests

Seals and ornaments use the built-in devices. `--official-crests` tries to read the
factions' crests from UESP's pictures instead (`CRESTS` in `crests.py`). The results vary:
what was read is saved in `crests/read/`, and a picture of your own in `crests/`, e.g.
`crests/redoran.png`, is used first. The crests are Bethesda's artwork and not included.

## Fixing numbers and water

Numbers placed here are used for layered maps, or with `--redraw-numbers`.
Water colours apply to every map.

Open `markers/<Town>.editor.html` in a browser. Click to place numbers, drag to
move, right-click to remove, shift-click water if the sea was not recognised.
Put the saved `<Town>.json` in `markers/` and run the same command again.
Delete the JSON to go back to automatic.

## If a key is missing

The key comes from the wiki page. If it is not recognised, the script saves the
page's markup to `markers/<Town>.key-debug.txt` and uses `keys/<Town>.txt` when
that file exists (one `1. Name` per line). Bal Foyen's is included.

## Options

| Option | Purpose |
| --- | --- |
| `--html FILE --image FILE` | use saved copies if the wiki refuses the download |
| `--water none` / `--water "#485a6e:12"` | no water / water colour, with tolerance |
| `--target mwse` | write for Map and Compass instead |
| `--path-prefix "..."` | change the folder part of `path` in `maps.lua` |
| `--seed N` | different stains, folds, torn edges and fillers |
| `--fillers 0` | most pictures in a map's empty parts, 0 to 3 (default 3) |
| `--type-size 32` | lettering size in pixels; sets the sheet's resolution |
| `--max-size 8192` | longest side allowed (2048, 4096 or 8192) |
| `--screen 16:10` | screen shape the sheet is fitted to (default 16:9) |
| `--no-banner`, `--banner FILE` | leave the banner out / use another image |
| `--format png` | other texture format |
| `--no-ocr` | skip number reading |

## Licences

UESP images are CC BY-SA 2.5: if a pack is shared, keep `CREDITS.txt` and the
same licence. The pictures in `images/satellite/` and `images/plans/` are from UESP too, by Tamriel Rebuilt and
Project Tamriel; `images/README.md` names each file. The fonts here are under the SIL Open Font License or the
Apache License 2.0 (`fonts/licences`).

Kingthings Petrock, which letters Cyrodiil and the Kingdom of Anvil, is free to use but marked "All Rights Reserved",
so it isn't included. Put it in `fonts/` as `KingthingsPetrock.ttf`; without it those two maps are lettered in Uncial Antiqua.

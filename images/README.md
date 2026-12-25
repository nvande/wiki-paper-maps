# images

Every picture that goes in by hand. Nothing here is written by the scripts, and nothing they need is kept anywhere else
(crest pictures go in `crests/`, see the main README).

    images/
        satellite/          the ground that the atlas is drawn from: one picture to a folder
            morrowind/      TR3-map-Cell_Export_Release.jpg
            cyrodiil/       PC3-map-Cell_Export_Release.jpg
            skyrim/         SHOTN-map-Cell_Export_Release.jpg
            tamriel/        Tamriel-satellite.jpg, the whole continent
        plans/              the planning maps, for the parts of a province that aren't released yet
            cyrodiil/       PT3-map-Province_Cyrodiil.png
            skyrim/         PT3-map-Skyrim_Home_of_the_Nords.png
        reference/          pictures only looked at, such as TR3-map-Regions.jpg; no script reads them
        test-page/          the scene behind the window on the testing page; any screenshot

Both kinds are files on the wiki: https://en.uesp.net/wiki/File:TR3-map-Cell_Export_Release.jpg and so on.
A planning map must be the original size, at 40 pixels to a cell; a smaller copy is refused.

## Replacing one

1. Put the new picture in the province's folder and take the old one out. The name doesn't matter, but there may be only
   one picture. To keep old ones, make a folder inside, such as `morrowind/old/`; it is ignored.
2. Run `python build_atlas.py`. Only the maps drawn from that picture are drawn again, with their highlights and cities.

A sharper or smaller copy of the same view needs nothing else. If the new one **shows more land**, its place on the
game's grid has changed. Set the new numbers under `satellite` in `data/<province>.json`, in game cells. A picture whose
shape doesn't fit those numbers is refused with a message. One that has moved but kept its shape can't be noticed, so
check that a few towns stand where they should.

**When a new area is released,** the clouds over it go once the province's satellite picture shows it and its numbers are
set. The planning map stays as it is. Without a planning map a province's map shows only what is released.

Tamriel's picture isn't from the wiki. It was painted for this tool, with the coasts of Lady Nerevar's map of Tamriel
(https://ladynerevar.com), so ask her before passing the maps on.

A province without a satellite picture is left out of the atlas. Morrowind's is always needed, and Tamriel appears once there are two.

The project on claude.ai can't store pictures as documents, so these are only here and on your own computer.

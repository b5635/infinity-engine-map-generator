# Infinity Engine Map Generator

Makes area backgrounds that look like Planescape: Torment and the other Infinity Engine games. You describe a place, or paint a rough layout, and it draws the map. Everything runs on your own graphics card.

Project page: <https://b5635.github.io/infinity-engine-map-generator/>

![The Create tab](assets/examples/create.png)

## What it does

- Makes maps from a description, with 26 ideas to start from
- Follows a layout you paint: ground here, houses there, water at the bottom
- Repaints one spot, or extends a map to any side
- Guesses where people can walk, and lets you paint, erase and go back to the original
- Finds your installed Infinity Engine games and opens their areas
- Exports WED, TIS, ARE and search map files for a test area
- Trains your own style on pictures or game areas
- Shows which models you have, and downloads more when you ask for them

![The Walk map tab](assets/examples/walkmap.png)

## Start

Double-click `Start.bat`. The first time it sets up its own Python inside the folder, which takes a few minutes. Then the app opens. If you don't have a model yet, the Models tab has them.

You need Windows 10 or 11 and an NVIDIA card with 6 GB or more. Training needs 12 GB. A model with everything around it takes 9 to 16 GB of disk space.

Without an NVIDIA card you can still paint layouts, fix walk maps, look at game areas and export.

Already use ComfyUI? Add its models folder on the Models tab, and Klein 9B files in there show up without downloading them again.

Prefer to download a model yourself? The Models tab says exactly where files go and what they need to be named, and anything you copy in shows up. The official Black Forest Labs page asks you to sign in and accept its license; the mirror the app downloads from does not.

## Read more

- [The project page](https://b5635.github.io/infinity-engine-map-generator/)
- [How it works](docs/GUIDE.md), also in the app under Help
- [Installing](docs/INSTALLATION.md)
- [When something goes wrong](docs/TROUBLESHOOTING.md)
- [About the models](docs/MODEL.md)
- [AGENTS.md](AGENTS.md) if you want to work on the code

## Limits

- The export makes a plain area: background, walk map, light map and height map. You add wall polygons, doors, exits and creatures in Near Infinity or DLTCEP.
- The walk map guess is a start. On areas it had never seen it got 86 to 91 percent of the cells right.
- The model draws small details like furniture and signs less cleanly than walls and ground. Fix a spot helps.

## License

The code is [MIT](LICENSE). So is the Sigil style. FLUX.2 Klein 9B has a non-commercial license from Black Forest Labs, so read that before you sell anything made with it.

This is a fan project. It has nothing to do with Beamdog or Wizards of the Coast. Maps you open from your games belong to the people who made them.

# How it works

## Your first map

1. Open the **Models** tab. If it says Ready, you're set. If not, press Download under Klein 9B Fast. The size that suits your card is already picked. You also want the Sigil style, which is small.
2. Go to **Create** and say what the map should show, or press Ideas.
3. Press Make map. The first one takes longer because the model has to load.

Maps are saved by themselves in the maps folder (File > Open maps folder). The strip at the bottom shows the earlier ones.

## Writing a good description

Say what the ground is, where the buildings stand and what's lying around. One or two sentences are enough:

> a wide empty packed dirt square in the lower half, crooked timber houses along the top, crates against the walls

The app adds the camera angle and the style's trigger word for you. Leave people out. They don't belong in the background, and the model draws them badly.

If a map is nearly right, untick New every time next to the seed. Then change a few words and make it again.

## Deciding where things go

On **Paint layout**, pick a starting shape and paint over it. Brown is ground, dark red is buildings, teal is water, and so on. Rough shapes are fine. Press Use this layout, describe the place, and make the map. You get a matching walk map with it.

## Fixing and growing a map

**Fix a spot** paints one part again. Brush over it, say what should be there, press Repaint.

**Extend** adds more map on one side. Game areas are often 2000 pixels or wider, and this is how to get there. It works best if the description fits the new part too. A walk map you already made is kept.

Every change is saved as a new picture, so the old one is still in the strip.

## Walk maps

The game needs to know where people can walk. On the **Walk map** tab, green is walkable and red is blocked.

- If you painted a layout, the walk map is already there. Otherwise press Guess from the picture and fix what it got wrong.
- The Original brush brings back what was there before, only where you paint. Back to original undoes everything.
- Clean up edges removes specks. Block cut-off spots closes places nobody can reach.

Export for the game writes the area files to a folder you pick. The README.txt in there says how to try the area out. The app never writes into a game folder.

What the export doesn't have: wall polygons, doors, exits and creatures. Add those with Near Infinity or DLTCEP.

## Maps from your games

**Game maps** finds your Infinity Engine games and shows every area. Open one to look at it, fix its walk map, or repaint parts of it. The game's own files stay as they are.

Those maps belong to the people who made the games. Keep them, and styles trained on them, to yourself unless you know you're allowed to share.

## Training your own style

You need an NVIDIA card with 12 GB or more, and the Klein 9B Base model from the Models tab. The Download button there needs no account. If you'd rather get the official Black Forest Labs files yourself, that page asks you to sign in and accept its license; the Models tab has a card explaining where to copy them.

1. On **Train**, give the style a name and add pictures or game areas. Ten is a minimum, and they should look like they belong together.
2. Say what each one shows. Describe the place, not the art style.
3. Make the training set and look through the tiles. Delete the bad ones.
4. Start training. It takes a few hours. A test picture shows up every 250 steps.

You can stop at any time and continue later. The finished style is on the Models tab.

## When something goes wrong

**Not enough graphics memory.** Close games and browsers with video, pick a smaller size, or get a smaller model.

**The map looks like a normal fantasy drawing.** Check on the Models tab that a style is picked.

**Everything is dark or muddy.** The Base model needs about 24 steps. The Fast one needs 4.

**There's a toolbar, text or a flat colored patch in the picture.** The model learned from game pictures and draws that now and then. Make the map again, or paint over it with Fix a spot.

**It ignores part of the description.** Shorten it, or paint a layout.

Anything else: Help > Open log folder. The newest lines in app.log say what happened.

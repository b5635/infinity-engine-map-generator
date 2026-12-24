# When something goes wrong

Two files usually say what happened: `logs\setup.log` for installing and `logs\app.log` for the app. Training writes `logs\training.log`. Help > Open log folder takes you there.

## It doesn't start

Run `Start.bat --debug` and read the last lines. `setup.bat` installs all packages again, which fixes most broken installs. If your antivirus removes files from `.venv`, make an exception for the folder.

## No NVIDIA card found

Update the driver from nvidia.com and restart the computer. AMD and Intel cards don't work for making maps. The other tabs do.

## Not enough graphics memory

Close games, other AI programs and browser tabs with video. If that doesn't help, pick a smaller size on the Create tab, or a smaller model on the Models tab.

## A download stops

Press Download again and it carries on where it was. Every file is checked at the end. A damaged one is deleted, and the app tells you.

If Hugging Face says no, the model wants you to accept its license first. Open its page while signed in and accept it, then download the files in your browser and copy them into the models folder - the Models tab has a card explaining where they go and what to name them. The models in the list don't need that.

## My model or style isn't in the list

- Model files need the name they had on Hugging Face, for example `flux-2-klein-9b-Q4_K_M.gguf`.
- Styles are `.safetensors` files. Greyed out ones were made for another model, mostly Klein 4B, and can't be used here.
- Press Look again after copying files into the folder.

## The maps don't look like Torment

Check that Planescape: Torment - Sigil is picked under Styles, and that the strength is near 100%. If you use Klein 9B Base, set the steps to about 24. With 8 it only makes mud.

## My game isn't found

Press Add a game folder and pick the one with `chitin.key` in it.

## An exported area crashes the game

Check the area name first, since it has to be one the game doesn't use. Then open the .WED and .ARE in Near Infinity, which points at broken parts. Exported files read back correctly in this app, but not every game version has been tried.

## Training stops or runs out of memory

Pick 768 as the tile size and make the set again. Close everything else that uses the card. What was saved is still there, so you can continue from it.

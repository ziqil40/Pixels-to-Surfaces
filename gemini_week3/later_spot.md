# Later (optional): Gemini on Spot the cow

Not part of the current run. Same routine as `PROMPTS.md`: one new chat per view, save the result as `view{k}.png` in the folder named in each section.

## Spot, plain gray (new-shape baseline)

- **Images:** `spot/multiview/inputs/view{k}_gray.png`
- **Save results to:** `spot/multiview/gemini_side/`

| View | Side description |
|---|---|
| 1 | *(none)* |
| 2 | This image shows the cow from behind and to its left, from above. The rear end is closest, at the lower right, and the head is farther away at the upper left, seen from behind, so the face is not visible. |
| 3 | This image shows the cow's right side, from slightly behind, at eye level. The head is at the upper right and faces away to the right, so the face is barely visible; the tail end is at the left. |
| 4 | This image shows the cow from below, from its front left. The head is at the upper left, seen from underneath; the belly fills the middle, with the udder near the center, and the legs point toward the camera. |
| 5 | This image shows the cow from behind and below. The hind legs and the rear end are in front, the belly is above them, and the head is hidden behind the body; only a horn and an ear stick out at the right, so the face is not visible. |
| 6 | This image shows the cow from above, from its front right. The back of the body is on the left; the head is on the right, seen from above, with the horns and ears around it, and the muzzle points toward the lower right. |

Every prompt ends with:

> Paint a realistic texture on this 3D cow: white with black spots, a pink nose and brown horns, like a cute toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. Don't change the background.

## Spot with contour lines

- **Images:** `spot/multiview/inputs/view{k}_gray_lines.png`
- **Save results to:** `spot/multiview/gemini_lines/`
- **Prompts:** the same as above, with this sentence added before "Paint a realistic texture …": *The thin black lines trace the outline and the folds of the surface: paint every feature exactly where these lines are, and do not draw the lines themselves in the result.*

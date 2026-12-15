# Gemini, week 3: Suzanne with more shape information

In week 2 Gemini got a plain gray render and redrew the shape (outline match 75%). Here it gets the same 6 views of Suzanne, each with more information about the shape:

| Folder | What Gemini gets | Why |
|---|---|---|
| `1_contour_lines` | the gray render with contour lines drawn on it (outline + suggestive contours) | the professor's suggestion: the lines mark exactly where the edges and folds are |
| `2_depth_map` | only a depth map (brighter = closer) | the whole shape, with no shading to interpret; ControlNet kept 98% of the outline with this map |
| `3_normal_map` | only a normal map (color = which way the surface faces) | the same shape as surface directions; ControlNet kept 97% |

## How to run

1. **Open a new Gemini chat for every image** (18 chats). Like week 2, a fresh chat means no view can copy another, so agreement between views is Gemini's own.
2. **Attach `input_viewK.png`** from the folder, paste the prompt for that folder and view (below), and send.
3. **Save Gemini's image in the same folder as `viewK.png`** (for example `1_contour_lines/view1.png`), renaming Gemini's download.
4. **Keep Gemini's first image.** Redo only if it returns no image or hands back the map itself, and note any redo in a `notes.txt` in that folder. Picking the best of several tries would make Gemini look more consistent than it is.
5. **When the folders are done, tell Claude.** They get scored like the other methods and added to the report.

If Gemini replies that it can't edit images, that comes from the chat mode, not the prompt (as in week 2): switch to the mode you used then.

Every prompt has three parts: what the image is, which side of the head the camera sees (the week 2 descriptions), and the painting request. Only the first part changes between folders, plus, for the two maps, a sentence asking for a color photo on a dark gray background. Results can then be compared with week 2 and with each other.


## 1_contour_lines: Contour lines

### View 1 (front)

This is a gray 3D render of a monkey head with thin black lines drawn on it. The lines trace the outline and the folds of the surface: paint every feature exactly where these lines are, and do not draw the lines themselves in the result. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. Don't change the background.

### View 2 (back, from below)

This is a gray 3D render of a monkey head with thin black lines drawn on it. The lines trace the outline and the folds of the surface: paint every feature exactly where these lines are, and do not draw the lines themselves in the result. It shows the monkey head from behind and below. The round shape is the back of the head, the two ears stick out on the left and right, and the part hanging down at the bottom is the chin, seen from behind. The face is on the far side and is not visible, so do not draw eyes, a nose or a mouth. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. Don't change the background.

### View 3 (top)

This is a gray 3D render of a monkey head with thin black lines drawn on it. The lines trace the outline and the folds of the surface: paint every feature exactly where these lines are, and do not draw the lines themselves in the result. It shows the monkey head from directly above. The top of the head fills the image, with the ears sticking out on the left and right. The face points toward the bottom of the image, so only the tops of the brows are visible along the bottom edge; the eyes, nose and mouth are hidden underneath and must not be drawn. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. Don't change the background.

### View 4 (right side)

This is a gray 3D render of a monkey head with thin black lines drawn on it. The lines trace the outline and the folds of the surface: paint every feature exactly where these lines are, and do not draw the lines themselves in the result. It shows the right side of the monkey head, from slightly behind and below. The face points toward the right edge of the image and is seen from the side, so the eyes, nose and mouth are not visible; only the side outline of the brow and the chin shows on the right. The ear is in the middle of the image and the back of the head is on the left. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. Don't change the background.

### View 5 (left side)

This is a gray 3D render of a monkey head with thin black lines drawn on it. The lines trace the outline and the folds of the surface: paint every feature exactly where these lines are, and do not draw the lines themselves in the result. It shows the left side of the monkey head, from slightly behind, at eye level. The face points toward the left edge of the image and is seen from the side, so the eyes, nose and mouth are not visible; only the side outline of the brow shows on the left. The ear is in the middle of the image and the back of the head is on the right. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. Don't change the background.

### View 6 (back, from above)

This is a gray 3D render of a monkey head with thin black lines drawn on it. The lines trace the outline and the folds of the surface: paint every feature exactly where these lines are, and do not draw the lines themselves in the result. It shows the monkey head from behind and above. The back and top of the head fill the image, with the ears at the lower left and right. The face is on the far side, facing away; only the tops of the brows show over the top edge of the head. Do not draw eyes, a nose or a mouth. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. Don't change the background.


## 2_depth_map: Depth map

### View 1 (front)

This is a depth map of a 3D monkey head: brighter means closer to the camera, darker means farther away, and the black background is empty space. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a depth map.

### View 2 (back, from below)

This is a depth map of a 3D monkey head: brighter means closer to the camera, darker means farther away, and the black background is empty space. It shows the monkey head from behind and below. The round shape is the back of the head, the two ears stick out on the left and right, and the part hanging down at the bottom is the chin, seen from behind. The face is on the far side and is not visible, so do not draw eyes, a nose or a mouth. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a depth map.

### View 3 (top)

This is a depth map of a 3D monkey head: brighter means closer to the camera, darker means farther away, and the black background is empty space. It shows the monkey head from directly above. The top of the head fills the image, with the ears sticking out on the left and right. The face points toward the bottom of the image, so only the tops of the brows are visible along the bottom edge; the eyes, nose and mouth are hidden underneath and must not be drawn. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a depth map.

### View 4 (right side)

This is a depth map of a 3D monkey head: brighter means closer to the camera, darker means farther away, and the black background is empty space. It shows the right side of the monkey head, from slightly behind and below. The face points toward the right edge of the image and is seen from the side, so the eyes, nose and mouth are not visible; only the side outline of the brow and the chin shows on the right. The ear is in the middle of the image and the back of the head is on the left. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a depth map.

### View 5 (left side)

This is a depth map of a 3D monkey head: brighter means closer to the camera, darker means farther away, and the black background is empty space. It shows the left side of the monkey head, from slightly behind, at eye level. The face points toward the left edge of the image and is seen from the side, so the eyes, nose and mouth are not visible; only the side outline of the brow shows on the left. The ear is in the middle of the image and the back of the head is on the right. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a depth map.

### View 6 (back, from above)

This is a depth map of a 3D monkey head: brighter means closer to the camera, darker means farther away, and the black background is empty space. It shows the monkey head from behind and above. The back and top of the head fill the image, with the ears at the lower left and right. The face is on the far side, facing away; only the tops of the brows show over the top edge of the head. Do not draw eyes, a nose or a mouth. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a depth map.


## 3_normal_map: Normal map

### View 1 (front)

This is a normal map of a 3D monkey head: each color shows which way that point of the surface faces (red = toward the right, green = up, blue = toward the camera), and the black background is empty space. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a normal map.

### View 2 (back, from below)

This is a normal map of a 3D monkey head: each color shows which way that point of the surface faces (red = toward the right, green = up, blue = toward the camera), and the black background is empty space. It shows the monkey head from behind and below. The round shape is the back of the head, the two ears stick out on the left and right, and the part hanging down at the bottom is the chin, seen from behind. The face is on the far side and is not visible, so do not draw eyes, a nose or a mouth. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a normal map.

### View 3 (top)

This is a normal map of a 3D monkey head: each color shows which way that point of the surface faces (red = toward the right, green = up, blue = toward the camera), and the black background is empty space. It shows the monkey head from directly above. The top of the head fills the image, with the ears sticking out on the left and right. The face points toward the bottom of the image, so only the tops of the brows are visible along the bottom edge; the eyes, nose and mouth are hidden underneath and must not be drawn. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a normal map.

### View 4 (right side)

This is a normal map of a 3D monkey head: each color shows which way that point of the surface faces (red = toward the right, green = up, blue = toward the camera), and the black background is empty space. It shows the right side of the monkey head, from slightly behind and below. The face points toward the right edge of the image and is seen from the side, so the eyes, nose and mouth are not visible; only the side outline of the brow and the chin shows on the right. The ear is in the middle of the image and the back of the head is on the left. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a normal map.

### View 5 (left side)

This is a normal map of a 3D monkey head: each color shows which way that point of the surface faces (red = toward the right, green = up, blue = toward the camera), and the black background is empty space. It shows the left side of the monkey head, from slightly behind, at eye level. The face points toward the left edge of the image and is seen from the side, so the eyes, nose and mouth are not visible; only the side outline of the brow shows on the left. The ear is in the middle of the image and the back of the head is on the right. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a normal map.

### View 6 (back, from above)

This is a normal map of a 3D monkey head: each color shows which way that point of the surface faces (red = toward the right, green = up, blue = toward the camera), and the black background is empty space. It shows the monkey head from behind and above. The back and top of the head fill the image, with the ears at the lower left and right. The face is on the far side, facing away; only the tops of the brows show over the top edge of the head. Do not draw eyes, a nose or a mouth. Paint a realistic texture on this 3D monkey head: brown fur with a cream-colored face, like a plush toy. Use soft, even lighting without strong shadows. Keep the exact same shape, outline, position, camera angle and image size. The result must be an ordinary color photo of the toy on a plain dark gray background, not a normal map.

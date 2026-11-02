"""Texture synthesis by quilting: Ziqi's course assignment (HW4), ported for this project.

The algorithm and the code structure are from the assignment. Changes, all marked "PORT:":
  1. Works on color (H x W x 3) images as well as grayscale; the seam cost adds up the
     difference over the R, G, B channels.
  2. No skimage / tqdm: sample_tiles uses numpy's sliding_window_view, the progress bar is gone.
  3. synth_quilt flips rows with np.swapaxes instead of .T, because .T on a color image
     also moves the color channel.
  4. quilt_demo extracts the database strips once, before the loop, instead of for every
     tile. Same result, much faster for a 1024 x 1024 output.
  5. New quilt_texture() wrapper: "give me a size x size texture from this sample".
"""
import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def shortest_path(costs):
    """
    This function takes an array of costs and finds a shortest path from the
    top to the bottom of the array which minimizes the total costs along the
    path. The path should not shift more than 1 location left or right between
    successive rows.

    Parameters
    ----------
    costs : 2D float array of shape HxW
        An array of cost values with W>=3

    Returns
    -------
    path : 1D array of length H
        indices of a vertical path.  path[i] contains the column index of
        the path for each row i.
    """
    nrows = costs.shape[0]
    ncols = costs.shape[1]

    # to keep the implementation simple, we will refuse to handle
    # the boundary case where the cost array is very narrow.
    assert(ncols >= 3)

    M = np.zeros_like(costs, dtype=float)
    Q = np.zeros_like(costs, dtype=int)

    # Base case: M[0, j] = C[0, j] (for row 0)
    M[0, :] = costs[0, :]

    # Recursion: compute M and Q row by row
    for i in range(1, nrows):
        # We look at the three neighbors in the previous row: [j-1, j, j+1]
        prev_row = M[i - 1, :]
        # To handle boundaries (j = 0 or j = W - 1), we pad the previous row with infinity
        padded = np.pad(prev_row, (1, 1), mode='constant', constant_values=np.inf)

        left = padded[:-2]
        center = padded[1:-1]
        right = padded[2:]

        # Stack them to find the min and argmin across columns efficiently
        stacked = np.stack([left, center, right])  # Shape (3, ncols)

        # vectorized computation: iterate every column j and add the min of three array's entry j
        M[i, :] = costs[i, :] + np.min(stacked, axis=0)

        # same as above but argmin is returning the indices: -1, 0, 1
        Q[i, :] = np.argmin(stacked, axis=0) - 1

    # Backtracking: Find the optimal path from bottom to top
    path = np.zeros(nrows, dtype=int)

    # Start at the index in the last row with the min total cost
    curr_col = np.argmin(M[-1, :])  # the min value column number of the last row
    path[-1] = curr_col

    for i in range(nrows - 1, 0, -1):
        curr_col = curr_col + Q[i, curr_col]
        path[i - 1] = curr_col

    return path


def stitch(left_image, right_image, overlap):
    """
    This function takes a pair of images with a specified overlap and stitches them
    togther by finding a minimal cost seam in the overlap region.

    Parameters
    ----------
    left_image : float array of shape HxW1 (or HxW1x3 for color)
    right_image : float array of shape HxW2 (or HxW2x3 for color)
    overlap : int
        Width of the overlap zone between left and right image

    Returns
    -------
    stitched : float array of shape Hx(W1+W2-overlap)
    """
    # inputs should be the same height
    assert(left_image.shape[0] == right_image.shape[0])
    assert(overlap >= 3)

    # Extract left and right images overlapped region
    left_strip = left_image[:, -overlap:]
    right_strip = right_image[:, :overlap]

    # The absolute value of difference for left and right image
    cost_matrix = np.absolute(left_strip - right_strip)
    if cost_matrix.ndim == 3:  # PORT: color, add up the difference over R, G, B
        cost_matrix = cost_matrix.sum(axis=2)

    # Find the seam with min difference
    seam = shortest_path(cost_matrix)

    # mask has boolean values, ex. Row 0: [0<1, 1<1, 2<1, 3<1, 4<1] -> [True, False, False, False, False]
    mask = np.arange(overlap) < seam[:, None]
    if left_strip.ndim == 3:  # PORT: same mask for every color channel
        mask = mask[:, :, None]

    # If value of mask is 1, return the position's left_strip value, otherwise, return right_strip value
    stitched_overlap = np.where(mask, left_strip, right_strip)
    stitched = np.concatenate([left_image[:, :-overlap], stitched_overlap, right_image[:, overlap:]], axis=1)

    assert(stitched.shape[0] == left_image.shape[0])
    assert(stitched.shape[1] == (left_image.shape[1] + right_image.shape[1] - overlap))

    return stitched


def synth_quilt(tile_map, tiledb, tilesize, overlap):
    """
    This function takes as input an array indicating the set of texture tiles
    to use at each location, an array containing the database of available texture
    tiles, tilesize and overlap parameters, and synthesizes the output texture by
    stitching together the tiles

    Parameters
    ----------
    tile_map : 2D array of int
        Array storing the indices of which tiles to paste down at each output location
    tiledb : 2D array of float
        Collection of sample tiles, ntiles x npixels, each tile stored as a row
    tilesize : (int,int)
        Size of a tile in pixels
    overlap : int
        Amount of overlap between tiles

    Returns
    -------
    output : float array
        The resulting synthesized texture
    """
    # PORT: a color tile is stored as tilesize[0] * tilesize[1] * 3 numbers
    nchan = tiledb.shape[1] // (tilesize[0] * tilesize[1])
    tile_shape = tuple(tilesize) + ((nchan,) if nchan > 1 else ())

    def flip(image):  # PORT: swap rows and columns but keep the color channel last
        return np.swapaxes(image, 0, 1)

    # This list will hold our completed horizontal strips (rows)
    completed_rows = []

    for i in range(tile_map.shape[0]):
        # Start the row with the very first tile in this map-row
        first_tile_vec = tiledb[tile_map[i, 0], :]  # one row in tiledb
        row_image = np.reshape(first_tile_vec, tile_shape)

        for j in range(1, tile_map.shape[1]):
            # Get the next tile in the row
            next_tile_vec = tiledb[tile_map[i, j], :]
            next_tile_image = np.reshape(next_tile_vec, tile_shape)

            row_image = stitch(row_image, next_tile_image, overlap)

        completed_rows.append(row_image)

    output = completed_rows[0]

    for k in range(1, len(completed_rows)):
        next_row = completed_rows[k]
        output = flip(stitch(flip(output), flip(next_row), overlap))

    return output


def sample_tiles(image, tilesize, randomize=True):
    """
    This function generates a library of tiles of a specified size from a given source image

    Parameters
    ----------
    image : float array of shape HxW (or HxWx3)
    tilesize : (int,int)
        Dimensions of the tiles in pixels

    Returns
    -------
    tiles : float array of shape numtiles x numpixels
        The library of tiles stored as vectors
    """
    # PORT: numpy instead of skimage.util.view_as_windows
    if image.ndim == 2:
        image = image[:, :, None]
    window = tuple(tilesize) + (image.shape[2],)
    tiles = sliding_window_view(image, window)[:, :, 0]
    ntiles = tiles.shape[0] * tiles.shape[1]
    npix = tiles.shape[2] * tiles.shape[3] * tiles.shape[4]

    print("library has ntiles = ", ntiles, "each with npix = ", npix)

    tiles = tiles.reshape((ntiles, npix))

    # randomize tile order
    if randomize:
        tiles = tiles[np.random.permutation(ntiles), :]

    return tiles


def topkmatch(tilestrip, dbstrips, k):
    """
    This function finds the top k candidate matches in dbstrips that
    are most similar to the provided tile strip.

    Parameters
    ----------
    tilestrip : 1D float array of length npixels
    dbstrips : 2D float array of size numtiles x npixels
    k : int
        Number of top candidate matches to sample from

    Returns
    -------
    matches : list of ints of length k
        The indices of the k top matching tiles
    """
    assert(k > 0)
    assert(dbstrips.shape[0] > k)
    # compute the squared error between tilestrip and all of the databasestrips
    error = (dbstrips - tilestrip)
    ssd = np.sum(error * error, axis=1)
    # sort by error and return the k-best matches (smallest error)
    ind = np.argsort(ssd)
    matches = ind[0:k]
    return matches


def quilt_demo(sample_image, ntilesout=(10, 20), tilesize=(30, 30), overlap=5, k=5):
    """
    This function takes an image and quilting parameters and synthesizes a
    new texture image by stitching together sampled tiles from the source image.

    Parameters
    ----------
    sample_image : float array, HxW (grayscale) or HxWx3 (color)
    ntilesout : list of int
        Dimensions of output in tiles, e.g. (3,4)
    tilesize : (int,int)
        Size of the tile in pixels
    overlap : int
        Amount of overlap between tiles
    k : int
        Number of top candidate matches to sample from

    Returns
    -------
    output : the resulting synthesized texture
    """
    if sample_image.ndim == 2:  # PORT: treat grayscale as a 1-channel image
        sample_image = sample_image[:, :, None]
    tile_shape = tuple(tilesize) + (sample_image.shape[2],)

    # generate database of tiles from sample
    tiledb = sample_tiles(sample_image, tilesize)

    # number of tiles in the database
    nsampletiles = tiledb.shape[0]

    if (nsampletiles < k):
        print("Error: tile database is not big enough!")

    # generate indices of the different tile strips so we can easily
    # extract the left, right, top or bottom overlap strip from a tile
    i, j, _ = np.mgrid[0:tile_shape[0], 0:tile_shape[1], 0:tile_shape[2]]
    top_ind = np.ravel_multi_index(np.where(i < overlap), tile_shape)
    bottom_ind = np.ravel_multi_index(np.where(i >= tilesize[0] - overlap), tile_shape)
    left_ind = np.ravel_multi_index(np.where(j < overlap), tile_shape)
    right_ind = np.ravel_multi_index(np.where(j >= tilesize[1] - overlap), tile_shape)

    # PORT: the database strips never change, so extract them once here
    dbstrips_left = tiledb[:, left_ind]
    dbstrips_top = tiledb[:, top_ind]
    dbstrips_both = np.concatenate((dbstrips_left, dbstrips_top), axis=1)

    # initialize an array to store which tile will be placed
    # in each location in the output image
    tile_map = np.zeros(ntilesout, 'int')

    for i in range(ntilesout[0]):
        for j in range(ntilesout[1]):

            if (i == 0) & (j == 0):  # first row first tile
                matches = np.random.randint(nsampletiles, size=k)  # choose k random tiles

            elif (i == 0):  # first row (but not first tile)
                left_tile = tile_map[i, j - 1]
                tilestrip = tiledb[left_tile, right_ind]
                matches = topkmatch(tilestrip, dbstrips_left, k)

            elif (j == 0):  # first column (but not first row)
                above_tile = tile_map[i - 1, j]
                tilestrip = tiledb[above_tile, bottom_ind]
                matches = topkmatch(tilestrip, dbstrips_top, k)

            else:  # neigbors above and to the left
                left_tile = tile_map[i, j - 1]
                tilestrip_1 = tiledb[left_tile, right_ind]
                above_tile = tile_map[i - 1, j]
                tilestrip_2 = tiledb[above_tile, bottom_ind]
                # concatenate the two strips
                tilestrip = np.concatenate((tilestrip_1, tilestrip_2))
                matches = topkmatch(tilestrip, dbstrips_both, k)

            # choose one of the k matches at random
            tile_map[i, j] = matches[np.random.randint(0, k)]

    output = synth_quilt(tile_map, tiledb, tilesize, overlap)

    return output


def quilt_texture(sample, size, tilesize=(30, 30), overlap=5, k=5, seed=0):
    """PORT: new wrapper. Synthesizes a size x size texture from a sample image."""
    np.random.seed(seed)
    step = tilesize[0] - overlap
    n = math.ceil((size - tilesize[0]) / step) + 1      # enough tiles to cover size pixels
    return quilt_demo(sample, ntilesout=(n, n), tilesize=tilesize, overlap=overlap, k=k)[:size, :size]

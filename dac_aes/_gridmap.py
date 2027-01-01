import copy
import math
import os

import numpy as np
from numpy.random import randn, rand


VALID_INTERSECTION = 0
FALL_OUT_INTERSECTION = 1
PARALLAL = 2
NO_VALID_INTERSECTION = 3

def is_inside_line_segment(x, y, x0, y0, x1, y1):
    """Return True if the (x, y) lies inside the line segment defined by
    (x0, y0) and (x1, y1)."""
    v0 = np.array([x0 - x, y0 - y]).reshape((2, 1))
    v1 = np.array([x1 - x, y1 - y]).reshape((2, 1))
    prod = v0.transpose().dot(v1)
    if prod <= 0:
        return True
    else:
        return False

def line_intersect(x0, y0, x1, y1, x2, y2, x3, y3, eps=1e-06):
    """
    Calculates the interscetion point of two line segments (x0, y0) - (x1, y1) and
    (x2, y2) - (x3, y3). 
    
    The return values are [x, y] and a flag. flag == VALID_INTERSECTION means a valid intersection 
    point is found. flag == FALL_OUT_INTERSECTION means intersection doese not fall into the line segments. 
    flag == PARALLEL means lines are parallel. flag == NO_VALID_INTERSECTION means other situations, 
    such as degenerated line segments.

    The function will test if these two lines are parallel by
    comparing the differences of x2 - x0 and x3 - x1, y2 - y0 and y3 - y1. If these 
    difference falls with in a range specified by eps, then these two lines are
    considered to be parallel to each other. If parallel lines are detected, this 
    function returns PARALLEL as the value of flag. eps must be a positive number.

    In case of non-parallel lines, the function calculates the intersection point
    with the extended lines of the input line segments. Then the intersection point
    is tested against the extent of these two lines. If the intersection falls into both
    of these line segments, then it is treated as a valid intersection, flag will be VALID_INTERSECTION. 
    Otherwise, flag will be FALL_OUT_INTERSECTION.

    For both the cases of flag == VALID_INTERSECTION and flag == FALL_OUT_INTERSECTION, the
    returned [x, y] contains the intersection point. For other cases, [x, y] is [None, None].
    """
    assert eps > 0
    if x0 <= x1:
        minX01, maxX01 = (x0, x1)
    else:
        minX01, maxX01 = (x1, x0)
    if x2 <= x3:
        minX23, maxX23 = (x2, x3)
    else:
        minX23, maxX23 = (x3, x2)
    if y0 <= y1:
        minY01, maxY01 = (y0, y1)
    else:
        minY01, maxY01 = (y1, y0)
    if y2 <= y3:
        minY23, maxY23 = (y2, y3)
    else:
        minY23, maxY23 = (y3, y2)
    x = None
    y = None
    flag = NO_VALID_INTERSECTION
    dx0 = x1 - x0
    dy0 = y1 - y0
    dx2 = x3 - x2
    dy2 = y3 - y2
    d01 = math.sqrt(dx0 ** 2 + dy0 ** 2)
    d23 = math.sqrt(dx2 ** 2 + dy2 ** 2)
    if d01 < eps:
        return ([x, y], flag)
    if d23 < eps:
        return ([x, y], flag)
    if math.fabs(math.fabs(dx0 * dx2 + dy0 * dy2) - d01 * d23) <= eps:
        return ([x, y], PARALLAL)
    a11 = dy0
    a12 = -dx0
    a21 = dy2
    a22 = -dx2
    AI = np.array([[a22, -a12], [-a21, a11]], dtype=np.float32) / (a11 * a22 - a12 * a21)
    RHS = np.array([x0 * y1 - x1 * y0, x2 * y3 - x3 * y2], dtype=np.float32).reshape((2, 1))
    X = AI.dot(RHS)
    x = X[0, 0]
    y = X[1, 0]
    if is_inside_line_segment(x, y, x0, y0, x1, y1) and is_inside_line_segment(x, y, x2, y2, x3, y3):
        flag = VALID_INTERSECTION
    else:
        flag = FALL_OUT_INTERSECTION
    return ([x, y], flag)

def two_point_distance(x0, y0, x1, y1):
    """Return the Euclidean distance between two x/y points."""
    dx = x1 - x0
    dy = y1 - y0
    return math.sqrt(dx ** 2 + dy ** 2)

def round_if_needed(x, eps=0.0001):
    """Round x to the nearest integer only when it is less than eps away."""
    if isinstance(x, (int, np.integer)):
        return x
    if x is None:
        return x
    temp = float(np.ceil(x))
    if temp - x < eps:
        return temp
    temp = float(np.floor(x))
    if x - temp < eps:
        return temp
    return float(x)

class GridMapException(Exception):

    def __init__(self, msg):
        """Store the GridMap error message."""
        self.msg = msg

    def __str__(self):
        """Return the stored error, index or coordinate as readable text."""
        return repr(self.msg)

class BlockIndex(object):

    def __init__(self, r, c):
        """Store integer row and column indices for one map cell."""
        assert isinstance(r, (int, np.integer))
        assert isinstance(c, (int, np.integer))
        self.r = r
        self.c = c
        self.size = 2

    def __str__(self):
        """Return the stored error, index or coordinate as readable text."""
        return 'index({}, {})'.format(self.r, self.c)

class BlockCoor(object):

    def __init__(self, x, y):
        """Store continuous x/y coordinates."""
        self.x = x
        self.y = y
        self.size = 2

    def __str__(self):
        """Return the stored error, index or coordinate as readable text."""
        return 'coor({}, {})'.format(self.x, self.y)

def two_coor_distance(c0, c1):
    """Return the Euclidean distance between two coordinate objects."""
    dx = c1.x - c0.x
    dy = c1.y - c0.y
    return math.sqrt(dx ** 2 + dy ** 2)

class BlockCoorDelta(object):

    def __init__(self, dx, dy):
        """Store a continuous dx/dy displacement."""
        self.dx = dx
        self.dy = dy
        self.size = 2

    def __str__(self):
        """Return the stored error, index or coordinate as readable text."""
        return 'CoorDelta({}, {})'.format(self.dx, self.dy)

    def convert_to_direction_delta(self):
        """Return the component-wise signs of the displacement as a new delta."""
        dx = 0
        dy = 0
        if self.dx > 0:
            dx = 1.0
        elif self.dx < 0:
            dx = -1.0
        if self.dy > 0:
            dy = 1.0
        elif self.dy < 0:
            dy = -1.0
        return BlockCoorDelta(dx, dy)

class Block(object):

    def __init__(self, x=0, y=0, h=1, w=1):
        """Initialize an axis-aligned block and its four corners."""
        if not isinstance(x, (int, np.integer)) or not isinstance(y, (int, np.integer)) or (not isinstance(h, (int, np.integer))) or (not isinstance(w, (int, np.integer))):
            raise TypeError('x, y, h, and w must be integers.')
        self.coor = [x, y]
        self.size = [h, w]
        self.corners = [[0, 0], [0, 0], [0, 0], [0, 0]]
        self.update_corners()
        self.name = 'Default name'
        self.id = 0
        self.color = '#FFFFFFFF'
        self.value = 0

    def update_corners(self):
        """Recompute the four corners after changing block coordinates or size."""
        x = self.coor[0]
        y = self.coor[1]
        h = self.size[0]
        w = self.size[1]
        self.corners = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]

    def set_coor(self, x, y, flagUpdate=True):
        """Set the integer block origin and optionally update its corners."""
        if not isinstance(x, (int, np.integer)) or not isinstance(y, (int, np.integer)):
            raise TypeError('x and y must be integers.')
        self.coor = [x, y]
        if True == flagUpdate:
            self.update_corners()

    def set_size(self, h, w, flagUpdate=True):
        """Set positive integer block dimensions and optionally update corners."""
        if not isinstance(h, (int, np.integer)) or not isinstance(w, (int, np.integer)):
            raise TypeError('h and w must be integers.')
        if h <= 0 or w <= 0:
            raise ValueError('h and w must be positive values, h = %d, w = %d' % (h, w))
        self.size = [h, w]
        if True == flagUpdate:
            self.update_corners()

    def set_coor_size(self, x, y, h, w):
        """Set block origin and dimensions, then update its corners."""
        self.set_coor(x, y, False)
        self.set_size(h, w)

    def get_coor(self, idx=0):
        """Return the selected corner coordinate; idx must be in [0, 3]."""
        if not isinstance(idx, (int, np.integer)):
            raise TypeError('idx must be an integer')
        if idx < 0 or idx > 3:
            raise IndexError('idx out of range, idx = %d' % idx)
        return self.corners[idx]

    def is_inside(self, x, y):
        """Test membership in the block using inclusive lower and exclusive upper bounds."""
        if x >= self.corners[0][0] and x < self.corners[1][0] and (y >= self.corners[0][1]) and (y < self.corners[3][1]):
            return True
        return False

class NormalBlock(Block):

    def __init__(self, x=0, y=0, h=1, w=1, value=-0.1):
        """Initialize a traversable block with its configured cell value."""
        super(NormalBlock, self).__init__(x, y, h, w)
        self.color = '#FFFFFFFF'
        self.name = 'NormalBlock'
        self.value = value

class ObstacleBlock(Block):

    def __init__(self, x=0, y=0, h=1, w=1, value=-10):
        """Initialize an obstacle block with its configured collision value."""
        super(ObstacleBlock, self).__init__(x, y, h, w)
        self.color = '#FF0000FF'
        self.name = 'ObstacleBlock'
        self.value = value

class StartingBlock(Block):

    def __init__(self, x=0, y=0, h=1, w=1, value=-0.1, startingPoint=None):
        """Initialize a start block and an optional point inside it."""
        super(StartingBlock, self).__init__(x, y, h, w)
        self.color = '#00FF00FF'
        self.name = 'StartingBlock'
        self.value = value
        self.startingPoint = [x + w / 2.0, y + h / 2.0]
        if startingPoint is not None:
            self.set_starting_point(startingPoint[0], startingPoint[1])

    def set_starting_point(self, x, y):
        """Set a start point only if it lies inside this block."""
        if self.is_inside(x, y):
            self.startingPoint = [x, y]
        else:
            raise GridMapException('Specified coordinate (%f, %f) is out of the range of the starting block ( %f <= x < %f, %f <= y < %f ).' % x, y, self.corners[0][0], self.corners[1][0], self.corners[0][1], self.corners[3][1])

    def get_starting_point_coor(self):
        """Return the start point as a new BlockCoor object."""
        coor = BlockCoor(self.startingPoint[0], self.startingPoint[1])
        return coor

    def get_starting_point_list(self):
        """Return the stored start-point list."""
        return self.startingPoint

class EndingBlock(Block):

    def __init__(self, x=0, y=0, h=1, w=1, value=100, endPoint=None):
        """Initialize an ending block and an optional point inside it."""
        super(EndingBlock, self).__init__(x, y, h, w)
        self.color = '#0000FFFF'
        self.name = 'EndingBlock'
        self.value = value
        self.endPoint = [x + w / 2.0, y + h / 2.0]
        if endPoint is not None:
            self.set_end_point(endPoint[0], endPoint[1])

    def set_end_point(self, x, y):
        """Set an end point only if it lies inside this block."""
        if self.is_inside(x, y):
            self.endPoint = [x, y]
        else:
            raise GridMapException('Specified coordinate (%f, %f) is out of the range of the ending block ( %f <= x < %f, %f <= y < %f ).' % x, y, self.corners[0][0], self.corners[1][0], self.corners[0][1], self.corners[3][1])

    def is_in_range(self, x, y, r):
        """Test whether a point is within nonnegative radius r of the end point."""
        if r < 0:
            raise GridMapException('r should not be negative. r = %f.' % r)
        dx = x - self.endPoint[0]
        dy = y - self.endPoint[1]
        d = math.sqrt(dx ** 2 + dy ** 2)
        if d <= r:
            return True
        else:
            return False

    def get_ending_point_coor(self):
        """Return the end point as a new BlockCoor object."""
        coor = BlockCoor(self.endPoint[0], self.endPoint[1])
        return coor

    def get_ending_point_list(self):
        """Return a copy of the end-point list."""
        return copy.deepcopy(self.endPoint)

def add_element_to_2D_list(ele, li):
    """
    This function tests the existance of ele in list li.
    If ele is not in li, then ele is appended to li.

    li is a 2D list. ele is supposed to have the same number of elements with 
    each element in list li.

    ele: A list.
    li: The targeting 2D list.
    """
    nLi = len(li)
    if 0 == nLi:
        li.append(ele)
        return
    nLi = len(li[0])
    nEle = len(ele)
    assert nLi == nEle and nLi != 0
    for e in li:
        count = 0
        for i in range(nEle):
            if ele[i] == e[i]:
                count += 1
        if nEle == count:
            return
    li.append(ele)

class GridMap2D(object):
    I_R = 0
    I_C = 1
    I_X = 0
    I_Y = 1

    def __init__(self, rows, cols, origin=[0, 0], stepSize=[1, 1], name='Default Name', outOfBoundValue=-10):
        """Configure grid dimensions, coordinate spacing and out-of-bounds value."""
        assert isinstance(rows, (int, np.integer))
        assert isinstance(cols, (int, np.integer))
        assert isinstance(origin[0], (int, np.integer))
        assert isinstance(origin[1], (int, np.integer))
        assert rows > 0
        assert cols > 0
        self.isInitialized = False
        self.name = name
        self.rows = rows
        self.cols = cols
        self.origin = copy.deepcopy(origin)
        self.stepSize = copy.deepcopy(stepSize)
        self.outOfBoundValue = outOfBoundValue
        self.valueStartingBlock = -0.1
        self.valueEndingBlock = 100
        self.valueNormalBlock = -0.1
        self.valueObstacleBlock = -10
        self.corners = []
        self.blockRows = []
        self.centerCoor = BlockCoor(0, 0)
        self.mapSize = [0, 0]
        self.haveStartingBlock = False
        self.startingBlockIdx = BlockIndex(0, 0)
        self.startingPoint = BlockCoor(0, 0)
        self.haveEndingBlock = False
        self.endingBlockIdx = BlockIndex(0, 0)
        self.endingPoint = BlockCoor(0, 0)
        self.obstacleIndices = []
        self.havePotentialValue = False
        self.potentialValuePerStep = 0.1
        self.potentialValueMax = 0

    def get_center_coor(self):
        """Return a copy of the map center coordinate."""
        return copy.deepcopy(self.centerCoor)

    def get_map_size(self):
        """Return a copy of the map height and width in coordinate units."""
        return copy.deepcopy(self.mapSize)

    def initialize(self):
        """Allocate normal cells and initialize map corners, center and physical size."""
        if True == self.isInitialized:
            raise GridMapException('Map already initialized.')
        self.blockRows = []
        rs = np.linspace(self.origin[GridMap2D.I_Y], self.origin[GridMap2D.I_Y] + self.rows - 1, self.rows, dtype=int)
        cs = np.linspace(self.origin[GridMap2D.I_X], self.origin[GridMap2D.I_X] + self.cols - 1, self.cols, dtype=int)
        h = self.stepSize[GridMap2D.I_Y]
        w = self.stepSize[GridMap2D.I_X]
        for r in rs:
            temp = []
            for c in cs:
                b = NormalBlock(c * w, r * h, h, w, self.valueNormalBlock)
                temp.append(b)
            self.blockRows.append(temp)
        self.corners.append([cs[0] * w, rs[0] * h])
        self.corners.append([(cs[-1] + 1) * w, rs[0] * h])
        self.corners.append([(cs[-1] + 1) * w, (rs[-1] + 1) * h])
        self.corners.append([cs[0] * w, (rs[-1] + 1) * h])
        self.centerCoor = BlockCoor((self.corners[1][GridMap2D.I_X] + self.corners[0][GridMap2D.I_X]) / 2.0, (self.corners[3][GridMap2D.I_Y] + self.corners[0][GridMap2D.I_Y]) / 2.0)
        self.mapSize = [self.corners[3][GridMap2D.I_Y] - self.corners[0][GridMap2D.I_Y], self.corners[1][GridMap2D.I_X] - self.corners[0][GridMap2D.I_X]]

    def get_block(self, index):
        """Return the block at the supplied row/column index."""
        if isinstance(index, BlockIndex):
            if index.r >= self.rows or index.c >= self.cols:
                raise IndexError('Index out of range. indx = [%d, %d]' % (index.r, index.c))
            return self.blockRows[index.r][index.c]
        elif isinstance(index, (list, tuple)):
            if index[GridMap2D.I_R] >= self.rows or index[GridMap2D.I_C] >= self.cols:
                raise IndexError('Index out of range. indx = [%d, %d]' % (index.r, index.c))
            return self.blockRows[index[GridMap2D.I_R]][index[GridMap2D.I_C]]

    def is_obstacle_block(self, index):
        """Test whether the indexed cell is an obstacle block."""
        b = self.get_block(index)
        return isinstance(b, ObstacleBlock)

    def is_ending_block(self, index):
        """Test whether the indexed cell is an ending block."""
        b = self.get_block(index)
        return isinstance(b, EndingBlock)

    def get_step_size(self):
        """[x, y]"""
        return self.stepSize

    def get_index_starting_block(self):
        """Return a copy of the index of the starting block."""
        if False == self.haveStartingBlock:
            raise GridMapException('No staring point set yet.')
        return copy.deepcopy(self.startingBlockIdx)

    def is_in_ending_block(self, coor):
        """Return ture if coor is in the ending block."""
        if True == self.is_out_of_or_on_boundary(coor):
            return False
        loc = self.is_corner_or_principle_line(coor)
        if True == loc[0] or True == loc[1] or True == loc[2]:
            return False
        idx = loc[3]
        if True == isinstance(self.blockRows[idx.r][idx.c], EndingBlock):
            return True
        return False

    def is_around_ending_block(self, coor, radius):
        """Return ture if coor is in a circle defined by the center of the ending block."""
        if True == self.is_out_of_or_on_boundary(coor):
            return False
        eb = self.get_block(self.endingBlockIdx)
        return eb.is_in_range(coor.x, coor.y, radius)

    def set_starting_block_s(self, r, c, value=None, startingPoint=None):
        """Set a start block by integer row/column and optional start point."""
        assert isinstance(r, (int, np.integer))
        assert isinstance(c, (int, np.integer))
        if True == self.is_ending_block(BlockIndex(r, c)):
            raise GridMapException('The target index for starting block (%d, %d) is already assigned to an ending block.' % (r, c))
        if True == self.haveStartingBlock:
            cl = self.get_block(self.startingBlockIdx).corners[0]
            self.overwrite_block(self.startingBlockIdx.r, self.startingBlockIdx.c, NormalBlock(cl[GridMap2D.I_X], cl[GridMap2D.I_Y], self.stepSize[GridMap2D.I_Y], self.stepSize[GridMap2D.I_X], value=self.valueNormalBlock))
        if value is not None:
            self.valueStartingBlock = value
        coor = self.convert_to_coordinates(BlockIndex(r, c))
        b = StartingBlock(coor.x, coor.y, self.stepSize[GridMap2D.I_Y], self.stepSize[GridMap2D.I_X], value=self.valueStartingBlock, startingPoint=startingPoint)
        self.overwrite_block(r, c, b)
        self.startingBlockIdx.r = r
        self.startingBlockIdx.c = c
        self.startingPoint = b.get_starting_point_coor()
        self.haveStartingBlock = True

    def set_starting_block(self, index, value=None, startingPoint=None):
        """Set a start block by BlockIndex and optional start point."""
        if isinstance(index, BlockIndex):
            if startingPoint is None:
                self.set_starting_block_s(index.r, index.c, value)
            else:
                self.set_starting_block_s(index.r, index.c, value, startingPoint=[startingPoint.x, startingPoint.y])
        elif isinstance(index, (list, tuple)):
            self.set_starting_block_s(index[GridMap2D.I_R], index[GridMap2D.I_C], value, startingPoint=startingPoint)
        else:
            raise TypeError('index should be an object of BlockIndex or a list or a tuple.')

    def add_obstacle_s(self, r, c, value=None):
        """Replace the specified row/column cell with an obstacle block."""
        assert isinstance(r, (int, np.integer))
        assert isinstance(c, (int, np.integer))
        if r == self.startingBlockIdx.r and c == self.startingBlockIdx.c:
            raise IndexError('Cannot turn a starting block (%d, %d) into obstacle.' % (r, c))
        if r == self.endingBlockIdx.r and c == self.endingBlockIdx.c:
            raise IndexError('Cannot turn a ending block (%d, %d) into obstacle.' % (r, c))
        if isinstance(self.get_block((r, c)), ObstacleBlock):
            return
        if value is not None:
            self.valueObstacleBlock = value
        coor = self.convert_to_coordinates(BlockIndex(r, c))
        self.overwrite_block(r, c, ObstacleBlock(coor.x, coor.y, self.stepSize[GridMap2D.I_Y], self.stepSize[GridMap2D.I_X], value=self.valueObstacleBlock))
        add_element_to_2D_list([r, c], self.obstacleIndices)

    def add_obstacle(self, index, value=None):
        """Replace the indexed cell with an obstacle block."""
        if isinstance(index, BlockIndex):
            self.add_obstacle_s(index.r, index.c, value)
        elif isinstance(index, (list, tuple)):
            self.add_obstacle_s(index[GridMap2D.I_R], index[GridMap2D.I_C], value)
        else:
            raise TypeError('index should be an object of BlockIndex or a list or a tuple.')

    def overwrite_block(self, r, c, b):
        """
        r: Row index.
        c: Col index.
        b: The new block.

        b will be assigned to the specified location by a deepcopy.
        The overwritten block does not share the same coordinates with b.
        The coordinates are assigned by the values of r and c.
        """
        assert r < self.rows
        assert c < self.cols
        temp = copy.deepcopy(b)
        temp.set_coor_size(c, r, self.stepSize[GridMap2D.I_Y], self.stepSize[GridMap2D.I_X])
        self.blockRows[r][c] = temp

    def is_out_of_or_on_boundary_s(self, x, y):
        """Test whether a coordinate is outside or exactly on the map boundary."""
        if x <= self.corners[0][GridMap2D.I_X] or x >= self.corners[1][GridMap2D.I_X] or y <= self.corners[0][GridMap2D.I_Y] or (y >= self.corners[3][GridMap2D.I_Y]):
            return True
        return False

    def is_out_of_or_on_boundary(self, coor):
        """Overloaded function. Vary only in the argument list."""
        if isinstance(coor, BlockCoor):
            return self.is_out_of_or_on_boundary_s(coor.x, coor.y)
        elif isinstance(coor, (list, tuple)):
            return self.is_out_of_or_on_boundary_s(coor[GridMap2D.I_X], coor[GridMap2D.I_Y])
        else:
            raise GridMapException('coor should be either an object of BlockCoor or a list')

    def is_out_of_boundary_s(self, x, y):
        """Test whether a coordinate is strictly outside the map boundary."""
        if x < self.corners[0][GridMap2D.I_X] or x > self.corners[1][GridMap2D.I_X] or y < self.corners[0][GridMap2D.I_Y] or (y > self.corners[3][GridMap2D.I_Y]):
            return True
        return False

    def is_out_of_boundary(self, coor):
        """Overloaded function. Vary only in the argument list."""
        if isinstance(coor, BlockCoor):
            return self.is_out_of_boundary_s(coor.x, coor.y)
        elif isinstance(coor, (list, tuple)):
            return self.is_out_of_boundary_s(coor[GridMap2D.I_X], coor[GridMap2D.I_Y])
        else:
            raise GridMapException('coor should be either an object of BlockCoor or a list')

    def get_index_by_coordinates_s(self, x, y):
        """
        It is assumed that (x, y) is inside the map boundaries.
        x and y are real values.
        A list of two elements is returned. The values inside the returned
        list is the row and column indices of the block.
        """
        c = int((1.0 * x - self.origin[GridMap2D.I_X]) / self.stepSize[GridMap2D.I_X])
        r = int((1.0 * y - self.origin[GridMap2D.I_Y]) / self.stepSize[GridMap2D.I_Y])
        return BlockIndex(r, c)

    def get_index_by_coordinates(self, coor):
        """Overloaded funcion. Only varys in the argument list."""
        if isinstance(coor, BlockCoor):
            return self.get_index_by_coordinates_s(coor.x, coor.y)
        elif isinstance(coor, (list, tuple)):
            return self.get_index_by_coordinates_s(coor[GridMap2D.I_X], coor[GridMap2D.I_Y])
        else:
            raise TypeError('coor should be either an object of BlcokCoor or a list')

    def sum_block_values(self, idxList):
        """
        Sum the values according to the index list in idxList.

        It is processed as follows:
        * If neighboring block is out of boundary, an outOfBoundaryValue will be added.
        * If neighboring block is an obstacle, the value of an obstacle well be added.
        * If no neighboring block is either out of boundary or an obstacle, only one normal block will be counted.
        """
        n = len(idxList)
        if 0 == n:
            raise GridMapException('The length of idxList must not be zero.')
        if 1 == n:
            idx = idxList[0]
            return self.blockRows[idx.r][idx.c].value
        flagHaveNormalBlock = False
        flagHaveNonNormalBlock = False
        val = 0
        valNB = 0
        valOB = 0
        for idx in idxList:
            if idx.r >= self.rows or idx.c >= self.cols or idx.r < 0 or (idx.c < 0):
                valOB = self.outOfBoundValue
                flagHaveNonNormalBlock = True
                continue
            b = self.blockRows[idx.r][idx.c]
            if isinstance(b, NormalBlock):
                flagHaveNormalBlock = True
                valNB = b.value
                continue
            if isinstance(b, ObstacleBlock):
                val += b.value
                flagHaveNonNormalBlock = True
                continue
        val += valOB
        if False == flagHaveNonNormalBlock and False == flagHaveNormalBlock:
            raise GridMapException('No blocks are recognized!')
        if False == flagHaveNonNormalBlock and True == flagHaveNormalBlock:
            val += valNB
        return val

    def evaluate_coordinate_s(self, x, y):
        """
        This function returns the value coresponds to coor. The rules are as follows:
        (1) If coor is out of boundary but not exactly on the boundary, an exception will be raised.
        (2) If coor is sitting on a block corner, the values from the neighboring 4 blocks will be summed.
        (3) If coor is sitting on a horizontal or vertical line but not a block corner, the neighboring 2 blocks will be summed.
        (4) If coor is inside a block, the value of that block will be returned.

        For summation, it is processed as follows:
        * If neighboring block is out of boundary, an outOfBoundaryValue will be added.
        * If neighboring block is an obstacle, the value of an obstacle well be added.
        * If no neighboring block is either out of boundary or an obstacle, only one normal block will be counted.
        """
        if True == self.is_out_of_boundary_s(x, y):
            raise GridMapException('Coordinate (%f, %f) out of boundary. Could not evaluate its value.' % (x, y))
        loc = self.is_corner_or_principle_line(BlockCoor(x, y))
        idxList = []
        idx = copy.deepcopy(loc[3])
        if True == loc[0]:
            idxList.append(copy.deepcopy(idx))
            idx.c -= 1
            idxList.append(copy.deepcopy(idx))
            idx.r -= 1
            idxList.append(copy.deepcopy(idx))
            idx.c += 1
            idxList.append(copy.deepcopy(idx))
        elif True == loc[1]:
            idxList.append(copy.deepcopy(idx))
            idx.r -= 1
            idxList.append(copy.deepcopy(idx))
        elif True == loc[2]:
            idxList.append(copy.deepcopy(idx))
            idx.c -= 1
            idxList.append(copy.deepcopy(idx))
        else:
            idxList.append(idx)
        val = self.sum_block_values(idxList)
        return val

    def evaluate_coordinate(self, coor):
        """Overloaded function. Only varys in argument list."""
        if isinstance(coor, BlockCoor):
            return self.evaluate_coordinate_s(coor.x, coor.y)
        elif isinstance(coor, (list, tuple)):
            return self.evaluate_coordinate_s(coor[GridMap2D.I_X], coor[GridMap2D.I_Y])
        else:
            raise TypeError('coor should be either an object of BlockCoor or a list.')

    def convert_to_coordinates_s(self, r, c):
        """Convert the index into the real valued coordinates."""
        assert isinstance(r, (int, np.integer))
        assert isinstance(c, (int, np.integer))
        return BlockCoor(c * self.stepSize[GridMap2D.I_X], r * self.stepSize[GridMap2D.I_Y])

    def convert_to_coordinates(self, index):
        """
        Overloaded function. Only various in the argument list.
        """
        if isinstance(index, BlockIndex):
            return self.convert_to_coordinates_s(index.r, index.c)
        elif isinstance(index, (list, tuple)):
            return self.convert_to_coordinates_s(index[GridMap2D.I_R], index[GridMap2D.I_C])
        else:
            raise TypeError('index must be either an ojbect of BlockIndex or a list.')

    def is_east_boundary(self, coor, eps=1e-06):
        """Return True if coordinate x lies on the east boundary of the map."""
        assert eps >= 0
        if 0 == eps:
            return coor.x == self.corners[1][0]
        else:
            return math.fabs(coor.x - self.corners[1][0]) < eps

    def is_north_boundary(self, coor, eps=1e-06):
        """Return True if coordinate y lies on the north boundary of the map."""
        assert eps >= 0
        if 0 == eps:
            return coor.y == self.corners[2][1]
        else:
            return math.fabs(coor.y - self.corners[2][1]) < eps

    def is_west_boundary(self, coor, eps=1e-06):
        """Return True if coordinate x lies on the west boundary of the map."""
        assert eps >= 0
        if 0 == eps:
            return coor.x == self.corners[0][0]
        else:
            return math.fabs(coor.x - self.corners[0][0]) < eps

    def is_south_boundary(self, coor, eps=1e-06):
        """Return True if coordinate y lies on the south boundary of the map."""
        assert eps >= 0
        if 0 == eps:
            return coor.y == self.corners[0][1]
        else:
            return math.fabs(coor.y - self.corners[0][1]) < eps

    def is_corner_or_principle_line(self, coor):
        """
        It is NOT rerquired that coor is inside the map.

        The return value contains 4 parts:
        (1) Ture if coor is precisely a corner.
        (2) Ture if coor lies on a horizontal principle line or is a corner.
        (3) Ture if coor lies on a vertical principle line or is a corner.
        (4) A BlockIndex object associated with coor.
        """
        if coor.x is None or coor.y is None:
            return (False, False, False, None)
        index = self.get_index_by_coordinates(coor)
        coor2 = self.convert_to_coordinates(index)
        res = [False, coor.y == coor2.y, coor.x == coor2.x, index]
        res[0] = res[1] == True and res[2] == True
        return res

class GridMapEnv(object):
    END_POINT_MODE_BLOCK = 1
    END_POINT_MODE_RADIUS = 2

    def __init__(self, name='DefaultGridMapEnv', gridMap=None, workingDir='./'):
        """Initialize the legacy environment wrapper around a GridMap2D instance."""
        self.name = name
        self.map = gridMap
        self.workingDir = workingDir
        self.renderDir = os.path.join(self.workingDir, 'Render')
        self.agentStartingLoc = None
        self.endPointMode = GridMapEnv.END_POINT_MODE_BLOCK
        self.endPointRadius = 1.0
        self.isTerminated = False
        self.nSteps = 0
        self.maxSteps = 0
        self.agentCurrentLoc = copy.deepcopy(self.agentStartingLoc)
        self.agentCurrentAct = None
        self.agentLocs = [copy.deepcopy(self.agentCurrentLoc)]
        self.agentActs = []
        self.totalValue = 0
        self.visAgentRadius = 1.0
        self.visPathArrowWidth = 1.0
        self.visIsForcePause = False
        self.visForcePauseTime = 1
        self.tryMoveMaxCount = 0
        self.nondimensionalStep = False
        self.nondimensionalStepRatio = 0.25
        self.actStepSize = [0, 0]
        self.flagActionClip = True
        self.actionClip = [-1, 1]
        self.normalizedCoordinate = False
        self.centerCoordinate = BlockCoor(0, 0)
        self.halfMapSize = [1, 1]
        self.isRandomCoordinating = False
        self.randomCoordinatingVariance = 0
        self.flagActionValue = False
        self.actionValueFactor = 1.0
        self.fig = None
        self.drawnAgentLocations = 0
        self.drawnAgentPaths = 0

    def clip_action(self, action):
        """Copy and clip each displacement component to the configured action bounds."""
        if False == self.flagActionClip:
            raise GridMapException('Action clipping is disabled.')
        clipped = copy.deepcopy(action)
        if action.dx < self.actionClip[0]:
            clipped.dx = self.actionClip[0]
        elif action.dx > self.actionClip[1]:
            clipped.dx = self.actionClip[1]
        if action.dy < self.actionClip[0]:
            clipped.dy = self.actionClip[0]
        elif action.dy > self.actionClip[1]:
            clipped.dy = self.actionClip[1]
        return clipped

    def randomize_action(self, coor, action):
        """Randomize the action."""
        ot = BlockCoor(coor.x + action.dx, coor.y + action.dy)
        ot.x += self.randomCoordinatingVariance * math.fabs(action.dx) * randn()
        ot.y += self.randomCoordinatingVariance * math.fabs(action.dy) * randn()
        return BlockCoorDelta(ot.x - coor.x, ot.y - coor.y)

    def reset(self):
        """Reset the evironment."""
        if self.map is None:
            raise GridMapException('Map is None.')
        self.drawnAgentLocations = 0
        self.drawnAgentPaths = 0
        index = self.map.get_index_starting_block()
        coor = self.map.convert_to_coordinates(index)
        sizeW = self.map.get_step_size()[GridMap2D.I_X]
        sizeH = self.map.get_step_size()[GridMap2D.I_Y]
        self.agentStartingLoc = BlockCoor(coor.x + sizeW / 2.0, coor.y + sizeH / 2.0)
        self.agentCurrentLoc = copy.deepcopy(self.agentStartingLoc)
        self.agentCurrentAct = BlockCoorDelta(0, 0)
        self.agentLocs = [copy.deepcopy(self.agentStartingLoc)]
        self.agentActs = []
        if True == self.nondimensionalStep:
            self.actStepSize[0] = self.nondimensionalStepRatio * (self.map.corners[1][GridMap2D.I_X] - self.map.corners[0][GridMap2D.I_X])
            self.actStepSize[1] = self.nondimensionalStepRatio * (self.map.corners[3][GridMap2D.I_Y] - self.map.corners[0][GridMap2D.I_Y])
        if True == self.normalizedCoordinate:
            self.centerCoordinate = self.map.get_center_coor()
            self.halfMapSize = self.map.get_map_size()
            self.halfMapSize[0] /= 2.0
            self.halfMapSize[1] /= 2.0
        self.nSteps = 0
        self.totalValue = 0
        self.isTerminated = False
        if sizeW <= sizeH:
            self.visAgentRadius = sizeW / 10.0
            self.visPathArrowWidth = sizeW / 10.0
        else:
            self.visAgentRadius = sizeH / 10.0
            self.visPathArrowWidth = sizeW / 10.0
        self.tryMoveMaxCount = max(self.map.rows, self.map.cols) * 2
        agentCurrentLocation = copy.deepcopy(self.agentCurrentLoc)
        if True == self.normalizedCoordinate:
            agentCurrentLocation.x = (agentCurrentLocation.x - self.centerCoordinate.x) / self.halfMapSize[GridMap2D.I_C]
            agentCurrentLocation.y = (agentCurrentLocation.y - self.centerCoordinate.y) / self.halfMapSize[GridMap2D.I_R]
        return agentCurrentLocation

    def step(self, action):
        """
        Return values are next state, reward value, termination flag, and None.
        action: An object of BlockCoorDelta.

        action will be deepcopied.
        """
        if True == self.isTerminated:
            raise GridMapException('Episode already terminated.')
        self.agentCurrentAct = copy.deepcopy(action)
        if True == self.flagActionClip:
            self.agentCurrentAct = self.clip_action(self.agentCurrentAct)
        if True == self.nondimensionalStep:
            self.agentCurrentAct.dx *= self.actStepSize[GridMap2D.I_X]
            self.agentCurrentAct.dy *= self.actStepSize[GridMap2D.I_Y]
        if True == self.isRandomCoordinating:
            self.agentCurrentAct = self.randomize_action(self.agentCurrentLoc, self.agentCurrentAct)
        newLoc, value, termFlag = self.try_move(self.agentCurrentLoc, self.agentCurrentAct)
        if True == self.flagActionValue:
            value -= self.actionValueFactor * max(action.dx ** 2 + action.dy ** 2 - 1.0 ** 2, 0.0)
        self.agentCurrentLoc = copy.deepcopy(newLoc)
        self.agentLocs.append(copy.deepcopy(self.agentCurrentLoc))
        self.agentActs.append(copy.deepcopy(self.agentCurrentAct))
        self.nSteps += 1
        self.totalValue += value
        if self.maxSteps > 0:
            if self.nSteps >= self.maxSteps:
                self.isTerminated = True
                termFlag = True
        if True == termFlag:
            self.isTerminated = True
        if True == self.normalizedCoordinate:
            newLoc.x = (newLoc.x - self.centerCoordinate.x) / self.halfMapSize[GridMap2D.I_C]
            newLoc.y = (newLoc.y - self.centerCoordinate.y) / self.halfMapSize[GridMap2D.I_R]
        return (newLoc, value, termFlag, {})

    def can_move_east(self, coor):
        """
        coor is an object of BlockCoor.
        """
        if True == self.map.is_east_boundary(coor):
            return False
        if True == self.map.is_north_boundary(coor) or True == self.map.is_south_boundary(coor):
            return False
        loc = self.map.is_corner_or_principle_line(coor)
        if True == loc[0] or True == loc[1]:
            if isinstance(self.map.get_block(loc[3]), ObstacleBlock):
                return False
            index = copy.deepcopy(loc[3])
            index.r -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            return True
        if True == loc[2]:
            if isinstance(self.map.get_block(loc[3]), ObstacleBlock):
                return False
        return True

    def can_move_northeast(self, coor):
        """
        coor is an object of BlockCoor.
        """
        if True == self.map.is_east_boundary(coor) or True == self.map.is_north_boundary(coor):
            return False
        loc = self.map.is_corner_or_principle_line(coor)
        if True == loc[0]:
            if isinstance(self.map.get_block(loc[3]), ObstacleBlock):
                return False
            else:
                return True
        if True == loc[1]:
            if isinstance(self.map.get_block(loc[3]), ObstacleBlock):
                return False
            else:
                return True
        if True == loc[2]:
            if isinstance(self.map.get_block(loc[3]), ObstacleBlock):
                return False
            else:
                return True
        return True

    def can_move_north(self, coor):
        """
        coor is an object of BlockCoor.
        """
        if True == self.map.is_north_boundary(coor):
            return False
        if True == self.map.is_east_boundary(coor) or True == self.map.is_west_boundary(coor):
            return False
        loc = self.map.is_corner_or_principle_line(coor)
        if True == loc[0] or True == loc[2]:
            if isinstance(self.map.get_block(loc[3]), ObstacleBlock):
                return False
            index = copy.deepcopy(loc[3])
            index.c -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            return True
        if True == loc[1]:
            if isinstance(self.map.get_block(loc[3]), ObstacleBlock):
                return False
        return True

    def can_move_northwest(self, coor):
        """
        coor is an object of BlockCoor.
        """
        if True == self.map.is_west_boundary(coor) or True == self.map.is_north_boundary(coor):
            return False
        loc = self.map.is_corner_or_principle_line(coor)
        if True == loc[0]:
            index = copy.deepcopy(loc[3])
            index.c -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            else:
                return True
        if True == loc[1]:
            index = copy.deepcopy(loc[3])
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            else:
                return True
        if True == loc[2]:
            index = copy.deepcopy(loc[3])
            index.c -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            else:
                return True
        return True

    def can_move_west(self, coor):
        """
        coor is an object of BlockCoor.
        """
        if True == self.map.is_west_boundary(coor):
            return False
        if True == self.map.is_north_boundary(coor) or True == self.map.is_south_boundary(coor):
            return False
        loc = self.map.is_corner_or_principle_line(coor)
        if True == loc[0]:
            index = copy.deepcopy(loc[3])
            index.c -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            index.r -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            return True
        if True == loc[1]:
            index = copy.deepcopy(loc[3])
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            index.r -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
        if True == loc[2]:
            index = copy.deepcopy(loc[3])
            index.c -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
        return True

    def can_move_southwest(self, coor):
        """
        coor is an object of BlockCoor.
        """
        if True == self.map.is_west_boundary(coor) or True == self.map.is_south_boundary(coor):
            return False
        loc = self.map.is_corner_or_principle_line(coor)
        if True == loc[0]:
            index = copy.deepcopy(loc[3])
            index.c -= 1
            index.r -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            else:
                return True
        if True == loc[1]:
            index = copy.deepcopy(loc[3])
            index.r -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            else:
                return True
        if True == loc[2]:
            index = copy.deepcopy(loc[3])
            index.c -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            else:
                return True
        return True

    def can_move_south(self, coor):
        """
        coor is an object of BlockCoor.
        """
        if True == self.map.is_south_boundary(coor):
            return False
        if True == self.map.is_east_boundary(coor) or True == self.map.is_west_boundary(coor):
            return False
        loc = self.map.is_corner_or_principle_line(coor)
        if True == loc[0]:
            index = copy.deepcopy(loc[3])
            index.r -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            index.c -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            return True
        if True == loc[2]:
            index = copy.deepcopy(loc[3])
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            index.c -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
        if True == loc[1]:
            index = copy.deepcopy(loc[3])
            index.r -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
        return True

    def can_move_southeast(self, coor):
        """
        coor is an object of BlockCoor.
        """
        if True == self.map.is_east_boundary(coor) or True == self.map.is_south_boundary(coor):
            return False
        loc = self.map.is_corner_or_principle_line(coor)
        if True == loc[0]:
            index = copy.deepcopy(loc[3])
            index.r -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            else:
                return True
        if True == loc[1]:
            index = copy.deepcopy(loc[3])
            index.r -= 1
            if isinstance(self.map.get_block(index), ObstacleBlock):
                return False
            else:
                return True
        if True == loc[2]:
            if isinstance(self.map.get_block(loc[3]), ObstacleBlock):
                return False
            else:
                return True
        return True

    def can_move(self, x, y, dx, dy):
        """Return True if the agent makes a valid line path 
        starts from (x, y) and goes to (x + dx, y + dy). Return False if 
        the agent could not go that direction."""
        coor = BlockCoor(x, y)
        if dx > 0 and dy == 0:
            return self.can_move_east(coor)
        elif dx > 0 and dy > 0:
            return self.can_move_northeast(coor)
        elif dx == 0 and dy > 0:
            return self.can_move_north(coor)
        elif dx < 0 and dy > 0:
            return self.can_move_northwest(coor)
        elif dx < 0 and dy == 0:
            return self.can_move_west(coor)
        elif dx < 0 and dy < 0:
            return self.can_move_southwest(coor)
        elif dx == 0 and dy < 0:
            return self.can_move_south(coor)
        elif dx > 0 and dy < 0:
            return self.can_move_southeast(coor)
        else:
            return False

    def try_move(self, coorOri, coorDelta):
        """
        coorOri is an object of BlockCoor. Will be deepcopied.
        coorDelta is the delta.

        Return new location coordinate, block value, flag of termination.
        """
        coor = copy.deepcopy(coorOri)
        val = 0
        coor.x = round_if_needed(coor.x)
        coor.y = round_if_needed(coor.y)
        delta = coorDelta.convert_to_direction_delta()
        idxH = BlockIndex(0, 0)
        idxV = BlockIndex(0, 0)
        coorH = BlockCoor(0, 0)
        coorV = BlockCoor(0, 0)
        tryCount = 0
        tryCoor = []
        tryCoorDelta = []
        if True == self.can_move(coor.x, coor.y, delta.dx, delta.dy):
            coorPre = copy.deepcopy(coor)
            while True:
                tryCoor.append(copy.deepcopy(coor))
                tryCoorDelta.append(copy.deepcopy(delta))
                if self.tryMoveMaxCount > 0 and tryCount >= self.tryMoveMaxCount:
                    print('coorOri = %s' % coorOri)
                    print('coorDelta = %s' % coorDelta)
                    n = len(tryCoor)
                    for i in range(n):
                        print('%s, %s' % (tryCoor[i], tryCoorDelta[i]))
                    raise GridMapException('try_move() reaches its maximum allowed moves.')
                else:
                    tryCount += 1
                index = self.map.get_index_by_coordinates(coor)
                loc = self.map.is_corner_or_principle_line(coor)
                if delta.dx >= 0:
                    idxV.c = index.c + int(delta.dx)
                elif True == loc[2]:
                    idxV.c = index.c + int(delta.dx)
                else:
                    idxV.c = index.c
                if delta.dy >= 0:
                    idxH.r = index.r + int(delta.dy)
                elif True == loc[1]:
                    idxH.r = index.r + int(delta.dy)
                else:
                    idxH.r = index.r
                coorV = self.map.convert_to_coordinates(idxV)
                coorH = self.map.convert_to_coordinates(idxH)
                [xV, yV], flagV = line_intersect(coorOri.x, coorOri.y, coorOri.x + coorDelta.dx, coorOri.y + coorDelta.dy, coorV.x, self.map.corners[0][GridMap2D.I_Y], coorV.x, self.map.corners[3][GridMap2D.I_Y])
                xV = round_if_needed(xV)
                yV = round_if_needed(yV)
                [xH, yH], flagH = line_intersect(coorOri.x, coorOri.y, coorOri.x + coorDelta.dx, coorOri.y + coorDelta.dy, self.map.corners[0][GridMap2D.I_X], coorH.y, self.map.corners[1][GridMap2D.I_X], coorH.y)
                xH = round_if_needed(xH)
                yH = round_if_needed(yH)
                if VALID_INTERSECTION == flagV:
                    distV = two_point_distance(coor.x, coor.y, xV, yV)
                else:
                    distV = 0
                if VALID_INTERSECTION == flagH:
                    distH = two_point_distance(coor.x, coor.y, xH, yH)
                else:
                    distH = 0
                auxV = self.map.is_corner_or_principle_line(BlockCoor(xV, yV))
                auxH = self.map.is_corner_or_principle_line(BlockCoor(xH, yH))
                if VALID_INTERSECTION == flagV and True == auxV[0] and (VALID_INTERSECTION == flagH) and (True == auxH[0]):
                    if xV is not None and yV is not None:
                        xi = xV
                        yi = yV
                    elif xH is not None and yH is not None:
                        xi = xH
                        yi = yH
                    else:
                        raise GridMapException('Vertical and horizontal intersections must not both be invalid.')
                    if True == self.map.is_out_of_or_on_boundary(BlockCoor(xi, yi)):
                        coorPre.x, coorPre.y = (coor.x, coor.y)
                        coor.x, coor.y = (xi, yi)
                        break
                    interIdxH = self.map.get_index_by_coordinates(BlockCoor(xi, yi))
                    flagCornerFoundObstacle = False
                    if False == flagCornerFoundObstacle and True == self.map.is_obstacle_block(interIdxH):
                        flagCornerFoundObstacle = True
                    interIdxH.c -= 1
                    if False == flagCornerFoundObstacle and True == self.map.is_obstacle_block(interIdxH):
                        flagCornerFoundObstacle = True
                    interIdxH.r -= 1
                    if False == flagCornerFoundObstacle and True == self.map.is_obstacle_block(interIdxH):
                        flagCornerFoundObstacle = True
                    interIdxH.c += 1
                    if False == flagCornerFoundObstacle and True == self.map.is_obstacle_block(interIdxH):
                        flagCornerFoundObstacle = True
                    if True == flagCornerFoundObstacle:
                        coorPre.x, coorPre.y = (coor.x, coor.y)
                        coor.x, coor.y = (xi, yi)
                        break
                    coorPre.x, coorPre.y = (coor.x, coor.y)
                    coor.x, coor.y = (xi, yi)
                    continue
                if VALID_INTERSECTION == flagV:
                    if VALID_INTERSECTION != flagH or distV < distH:
                        if True == self.map.is_out_of_or_on_boundary(BlockCoor(xV, yV)):
                            coorPre.x, coorPre.y = (coor.x, coor.y)
                            coor.x, coor.y = (xV, yV)
                            break
                        interIdxV = self.map.get_index_by_coordinates(BlockCoor(xV, yV))
                        if delta.dx < 0:
                            interIdxV.c -= 1
                        if True == self.map.is_obstacle_block(interIdxV):
                            coorPre.x, coorPre.y = (coor.x, coor.y)
                            coor.x, coor.y = (xV, yV)
                            break
                        if loc[1] == True and delta.dy == 0:
                            interIdxV.r -= 1
                        if True == self.map.is_obstacle_block(interIdxV):
                            coorPre.x, coorPre.y = (coor.x, coor.y)
                            coor.x, coor.y = (xV, yV)
                            break
                        coorPre.x, coorPre.y = (coor.x, coor.y)
                        coor.x, coor.y = (xV, yV)
                        continue
                if VALID_INTERSECTION == flagH:
                    if True == self.map.is_out_of_or_on_boundary(BlockCoor(xH, yH)):
                        coorPre.x, coorPre.y = (coor.x, coor.y)
                        coor.x, coor.y = (xH, yH)
                        break
                    interIdxH = self.map.get_index_by_coordinates(BlockCoor(xH, yH))
                    if delta.dy < 0:
                        interIdxH.r -= 1
                    if True == self.map.is_obstacle_block(interIdxH):
                        coorPre.x, coorPre.y = (coor.x, coor.y)
                        coor.x, coor.y = (xH, yH)
                        break
                    if loc[2] == True and delta.dx == 0:
                        interIdxH.c -= 1
                    if True == self.map.is_obstacle_block(interIdxH):
                        coorPre.x, coorPre.y = (coor.x, coor.y)
                        coor.x, coor.y = (xH, yH)
                        break
                    coorPre.x, coorPre.y = (coor.x, coor.y)
                    coor.x, coor.y = (xH, yH)
                    continue
                coorPre.x, coorPre.y = (coor.x, coor.y)
                coor.x = coorOri.x + coorDelta.dx
                coor.y = coorOri.y + coorDelta.dy
                break
            if True == self.map.is_out_of_boundary(coor):
                s = 'Out of boundary before evaluation. coorOri = %s, coorDelta - %s' % (coorOri, coorDelta)
                print(s)
                coor.x, coor.y = (coorPre.x, coorPre.y)
                print('Rolled back to previous coordinate (%f, %f)' % (coor.x, coor.y))
            if False == self.map.is_in_ending_block(coor):
                val = self.map.evaluate_coordinate(coor)
        else:
            val = self.map.evaluate_coordinate(coor)
        flagTerm = False
        if GridMapEnv.END_POINT_MODE_BLOCK == self.endPointMode:
            if True == self.map.is_in_ending_block(coor):
                flagTerm = True
                val += self.map.valueEndingBlock
        elif GridMapEnv.END_POINT_MODE_RADIUS == self.endPointMode:
            if True == self.map.is_around_ending_block(coor, self.endPointRadius):
                flagTerm = True
                val += self.map.valueEndingBlock
        else:
            raise GridMapException('Unexpected self.endPointMode. self.endPointMode = {}'.format(self.endPointMode))
        return (coor, val, flagTerm)

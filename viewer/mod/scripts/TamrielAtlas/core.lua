-- How the atlas behaves: which map is open, where it is panned and zoomed to, what the
-- cursor is over, and what a click does. Nothing in here touches OpenMW, so the same file
-- runs in the game, on the testing page and in the tests.
--
-- Two kinds of position are used. "Sheet" is pixels of a map's own picture. "View" is
-- pixels of the part of the window that shows it, from its top left corner.

local Core = {}
Core.__index = Core

local DRAG = 6          -- pixels the cursor may slip during a click
local CLOSEST = 1.6     -- how many times its own size a picture may be shown
local ZOOM_STEP = 1.25  -- for one notch of the wheel
local GLIDE = 14        -- how quickly the view catches up with where it is going
local FADE = 9          -- how quickly highlights come and go
local LIFT = 16         -- the same for towns
local SIGN = 0.25       -- how large the way up and the zoom are shown, against their pictures
local GAP = 12          -- between them and the edge of the view
local PRESS = 1.5       -- how much a press on + or - zooms
local TURN = 0.22       -- seconds for one map to give way to the next

-- What lies over the map and stays where it is. `look` finds these as it finds places and areas.
local CONTROLS = { 'up', 'in', 'out', 'track' }
local ZOOM = {
	['in'] = { kind = 'in', item = { name = 'Zoom in' } },
	out = { kind = 'out', item = { name = 'Zoom out' } },
	track = { kind = 'track', item = { name = 'Zoom' } },
}

local function clamp(v, lo, hi)
	if v < lo then return lo end
	if v > hi then return hi end
	return v
end

--- `data` is what build.py writes. `on` may hold the functions opened(map) and moved().
function Core.new(data, on)
	local self = setmetatable({}, Core)
	self.data, self.on = data, on or {}
	self.w, self.h = 100, 100
	self.history = {}
	self.fades = {}         -- how far each area is lit, from 0 to 1
	self.lifts = {}         -- and each town
	self.glow = {}          -- and each of the CONTROLS
	self.age = 0
	self.dirty = true
	return self
end

function Core:get(id)
	return self.data.maps[id]
end

-- The view ------------------------------------------------------------------

function Core:fitting(map)
	return math.min(self.w / map.width, self.h / map.height)
end

--- The smallest and the largest scale of a map.
function Core:range(map)
	local least = self:fitting(map)
	return least, math.max(least * 1.5, CLOSEST)
end

--- Keep a view within bounds: never smaller than the window, never past the sheet's edge.
function Core:bound(view, map)
	view.s = clamp(view.s, self:range(map))
	local halfW, halfH = self.w / 2 / view.s, self.h / 2 / view.s
	view.x = map.width <= 2 * halfW and map.width / 2 or clamp(view.x, halfW, map.width - halfW)
	view.y = map.height <= 2 * halfH and map.height / 2 or clamp(view.y, halfH, map.height - halfH)
	return view
end

function Core:whole(map)
	return self:bound({ x = map.width / 2, y = map.height / 2, s = 0 }, map)
end

local function copy(v)
	return { x = v.x, y = v.y, s = v.s }
end

function Core:resize(w, h)
	w, h = math.max(1, w), math.max(1, h)
	if w == self.w and h == self.h then return end
	local whole = self.map and self.goal.s <= self:fitting(self.map) * 1.001
	self.w, self.h = w, h
	if self.map then
		-- A map that was shown whole stays whole.
		self.goal = whole and self:whole(self.map) or self:bound(self.goal, self.map)
		self.view = copy(self.goal)
	end
	self.before = nil
	self.dirty = true
end

function Core:toSheet(x, y)
	local v = self.view
	return v.x + (x - self.w / 2) / v.s, v.y + (y - self.h / 2) / v.s
end

function Core:toView(x, y, view)
	local v = view or self.view
	return (x - v.x) * v.s + self.w / 2, (y - v.y) * v.s + self.h / 2
end

-- Moving between maps -------------------------------------------------------

function Core:show(id, view)
	local map = self:get(id)
	if not map then return false end
	if self.map then
		self.before = { map = self.map, view = copy(self.view) }
		self.age = 0
	end
	self.map = map
	self.goal = view and self:bound(copy(view), map) or self:whole(map)
	self.view = copy(self.goal)
	self.fades, self.lifts, self.over, self.held = {}, {}, nil, nil
	local out = map.parent and self:get(map.parent)
	self.way = out and { kind = 'up', item = { name = 'Up to ' .. out.title }, target = out.id } or nil
	self.dirty = true
	if self.on.opened then self.on.opened(map) end
	return true
end

function Core:open(id)
	if self.map and self.map.id == id or not self:get(id) then return false end
	if self.map then
		self.history[#self.history + 1] = { id = self.map.id, view = copy(self.goal) }
		if #self.history > 50 then table.remove(self.history, 1) end
	end
	return self:show(id)
end

--- The map that was open before, just as it was left.
function Core:back()
	local last = table.remove(self.history)
	return last ~= nil and self:show(last.id, last.view)
end

function Core:canBack()
	return #self.history > 0
end

--- What to remember of the open map, so that `restore` can show it again. Measured against the sheet, whose picture
--- may have another size in the next version. A map that is shown whole has no spot, and will fit a window of any size.
function Core:remember()
	local map, v = self.map, self.goal
	if not map then return nil end
	if v.s <= self:fitting(map) * 1.001 then return { map = map.id } end
	return { map = map.id, x = v.x / map.width, y = v.y / map.height, s = v.s * map.width }
end

--- Show what was remembered. Returns false if there is nothing, or if that map isn't installed any more.
function Core:restore(was)
	local map = was and was.map and self:get(was.map)
	if not map then return false end
	return self:show(map.id, was.s and { x = was.x * map.width, y = was.y * map.height, s = was.s / map.width } or nil)
end

--- One level out: from a town to its region, and so on.
function Core:up()
	return self.map ~= nil and self.map.parent ~= nil and self:open(self.map.parent)
end

--- Where the way up is: in the bottom right corner of the view, whatever the map does under it. The outermost map has none.
--- Left, top, width and height in the view, without the shadow round it.
function Core:corner()
	local up = self.data.marks.up
	local w, h = (up.w - 2 * up.pad) * SIGN, (up.h - 2 * up.pad) * SIGN
	return self.w - GAP - w, self.h - GAP - h, w, h
end

--- Where the zoom is: halfway down the left side of the view. Left, top, width and height, and how far
--- the middle of + and - and the ends of the track are from its own ends.
function Core:side()
	local z = self.data.marks.zoom
	local w, h = (z.w - 2 * z.pad) * SIGN, (z.h - 2 * z.pad) * SIGN
	return GAP, (self.h - h) / 2, w, h, z.button * SIGN, z.track * SIGN
end

--- Which of the CONTROLS is at a point of the view, or nil.
function Core:control(x, y)
	local left, top, w, h = self:corner()
	if self.way and x >= left and y >= top and x <= left + w and y <= top + h then return 'up' end
	local _, track
	left, top, w, h, _, track = self:side()
	if x < left or y < top or x > left + w or y > top + h then return nil end
	return y < top + track - 8 and 'in' or y > top + h - track + 8 and 'out' or 'track'
end

--- How far the open map is zoomed in, from 0 to 1. Every step of the wheel is as long on the track.
function Core:zoomed()
	local least, most = self:range(self.map)
	return clamp(math.log(self.view.s / least) / math.log(most / least), 0, 1)
end

--- Zoom to a scale, about the middle of the view.
function Core:zoomTo(s)
	self.goal.s = s
	self:bound(self.goal, self.map)
	self.dirty = true
end

--- Zoom to where the track is touched.
function Core:slide(y)
	local _, top, _, h, _, track = self:side()
	local least, most = self:range(self.map)
	self:zoomTo(least * (most / least) ^ clamp((top + h - track - y) / (h - 2 * track), 0, 1))
end

--- The maps from the outermost one down to this one.
function Core:trail()
	local out, map = {}, self.map
	while map do
		table.insert(out, 1, map)
		map = map.parent and self:get(map.parent)
	end
	return out
end

--- The next or previous map of the same town.
function Core:turn(step)
	local set = self.map and self.map.set
	if not set then return false end
	for i, id in ipairs(set) do
		if id == self.map.id then
			local to = set[(i - 1 + step) % #set + 1]
			if to == id then return false end
			return self:show(to)
		end
	end
	return false
end

-- What is where -------------------------------------------------------------

--- The number of the area at a point of the sheet, or nil. The builder has worked out who
--- owns each spot, stored row by row as {last column, area, last column, area, ...}.
function Core:areaAt(map, x, y)
	local grid, plate = map.grid, map.plate
	if not grid then return nil end
	local u, v = (x - plate.x) / plate.w, (y - plate.y) / plate.h
	if u < 0 or v < 0 or u >= 1 or v >= 1 then return nil end
	local row, column = grid.rows[math.floor(v * grid.h) + 1], math.floor(u * grid.w) + 1
	for i = 1, #row, 2 do
		if column <= row[i] then
			return row[i + 1] > 0 and row[i + 1] or nil
		end
	end
	return nil
end

--- The number of the place at a point of the sheet, or nil. Its name counts as part of it, unless
--- another place's sign is there. `linked` picks those that have a map of their own, or those without.
function Core:placeAt(map, x, y, scale, linked)
	local best, nearest
	for i, p in ipairs(map.points or {}) do
		local far = math.sqrt((p.x - x) ^ 2 + (p.y - y) ^ 2)
		if (p.target ~= nil) == linked and far <= math.max(p.r, 11 / scale) and (not nearest or far < nearest) then
			best, nearest = i, far
		end
	end
	if best then return best end
	for i, p in ipairs(map.points or {}) do
		local t = p.tag
		if (p.target ~= nil) == linked and t and x >= t.x and y >= t.y and x <= t.x + t.w and y <= t.y + t.h then best = i end
	end
	return best
end

--- What is at a point of the sheet, and the `target` that a click there opens. Towns with a map come
--- first, then other places, then the land. A place without a map leaves clicks to the land `under` it.
function Core:find(map, x, y, scale)
	local town = self:placeAt(map, x, y, scale, true)
	if town then return { kind = 'point', index = town, item = map.points[town], target = map.points[town].target } end
	local area = self:areaAt(map, x, y)
	local target = area and map.areas[area].target
	local place = self:placeAt(map, x, y, scale, false)
	if place then return { kind = 'point', index = place, item = map.points[place], under = area, target = target } end
	if area then return { kind = 'area', index = area, item = map.areas[area], under = area, target = target } end
	return nil
end

function Core:look()
	local now
	local on = self.held and self.held.on or self.cursor and self:control(self.cursor.x, self.cursor.y)
	if self.held and self.held.moved then
		now = nil
	elseif on then
		if on == 'up' then now = self.way else now = ZOOM[on] end
	elseif self.cursor and self.map then
		local x, y = self:toSheet(self.cursor.x, self.cursor.y)
		now = self:find(self.map, x, y, self.view.s)
	end
	local was = self.over
	if (now and now.item) ~= (was and was.item) or (now and now.under) ~= (was and was.under) then
		self.over = now
		self.dirty = true
	end
end

-- The mouse -----------------------------------------------------------------

function Core:press(x, y, button)
	self.cursor = { x = x, y = y }
	local on = self:control(x, y)
	if not on then self.goal = copy(self.view) end      -- another press on + adds to the one before
	self.held = { x = x, y = y, button = button, from = copy(self.view), moved = false, on = on }
	if on == 'track' and button == 1 then self:slide(y) end
end

function Core:move(x, y)
	self.cursor = { x = x, y = y }
	if self.over then self.dirty = true end     -- its name follows the cursor
	local held = self.held
	if held and held.on == 'track' and held.button == 1 then self:slide(y) end
	if held and held.button == 1 and not held.on then
		local dx, dy = x - held.x, y - held.y
		if held.moved or math.abs(dx) + math.abs(dy) > DRAG then
			held.moved = true
			self.goal.x, self.goal.y = held.from.x - dx / held.from.s, held.from.y - dy / held.from.s
			self:bound(self.goal, self.map)
			self.view = copy(self.goal)
			self.dirty = true
		end
	end
	self:look()
end

--- Returns true if the click opened another map.
function Core:release(x, y, button)
	local held = self.held
	self.held = nil
	self.cursor = { x = x, y = y }
	if held and held.on then                    -- nothing under the CONTROLS can be clicked, not even where they do nothing
		self:look()
		if button ~= 1 or held.button ~= 1 or self:control(x, y) ~= held.on then return false end
		if held.on == 'up' then return self:up() end
		if held.on == 'in' then self:zoomTo(self.goal.s * PRESS) end
		if held.on == 'out' then self:zoomTo(self.goal.s / PRESS) end
		return false
	end
	if not held or held.moved or held.button ~= button
		or math.abs(x - held.x) + math.abs(y - held.y) > DRAG then
		self:look()
		return false
	end
	if button == 3 then return self:up() end
	if button ~= 1 then return false end
	local sx, sy = self:toSheet(x, y)
	local hit = self:find(self.map, sx, sy, self.view.s)
	return hit ~= nil and hit.target ~= nil and self:open(hit.target)
end

function Core:leave()
	if self.held and (self.held.moved or self.held.on == 'track') then return end
	self.cursor, self.held = nil, nil
	self:look()
end

--- Zoom by some notches of the wheel, keeping the spot under the cursor where it is.
function Core:wheel(notches)
	if not self.map or self.held then return end
	local at = self.cursor
	if not at or self:control(at.x, at.y) then at = { x = self.w / 2, y = self.h / 2 } end
	local goal = self.goal
	local x = goal.x + (at.x - self.w / 2) / goal.s
	local y = goal.y + (at.y - self.h / 2) / goal.s
	goal.s = goal.s * ZOOM_STEP ^ notches
	self:bound(goal, self.map)
	goal.x = x - (at.x - self.w / 2) / goal.s
	goal.y = y - (at.y - self.h / 2) / goal.s
	self:bound(goal, self.map)
	self.dirty = true
end

-- The player ----------------------------------------------------------------

--- Where the player is, in cells, or nil if that isn't known.
function Core:setPlayer(x, y)
	local at = x and { x = x, y = y } or nil
	local was = self.player
	if (at == nil) ~= (was == nil) or at and (math.abs(at.x - was.x) + math.abs(at.y - was.y) > 0.002) then
		self.player = at
		self.dirty = true
	end
end

--- The player's place on a sheet, or nil if it isn't on that map.
function Core:playerOn(map)
	local p, c = self.player, map.cells
	if not p or not c or p.x < c[1] or p.x > c[3] or p.y < c[2] or p.y > c[4] then return nil end
	return map.plate.x + (p.x - c[1]) / (c[3] - c[1]) * map.plate.w,
		map.plate.y + (c[4] - p.y) / (c[4] - c[2]) * map.plate.h
end

--- The closest map that the player is on, found by walking inwards from the outermost.
function Core:home()
	local map = self:get(self.data.root)
	for _ = 1, 10 do
		local x, y = self:playerOn(map)
		local area = x and self:areaAt(map, x, y)
		local inner = area and self:get(map.areas[area].target)
		if not inner or inner.parent ~= map.id then break end
		map = inner
	end
	return map.id
end

-- Time ----------------------------------------------------------------------

function Core:update(dt)
	if not self.map then return end
	dt = math.min(dt, 0.1)
	local v, g = self.view, self.goal
	if math.abs(v.s / g.s - 1) + (math.abs(v.x - g.x) + math.abs(v.y - g.y)) * g.s > 0.002 then
		local k = 1 - math.exp(-GLIDE * dt)
		-- The scale glides, and the middle with it, so the spot under the cursor stays put.
		local s = v.s * (g.s / v.s) ^ k
		local part = math.abs(1 / g.s - 1 / v.s) > 1e-9 and (1 / s - 1 / v.s) / (1 / g.s - 1 / v.s) or k
		v.x, v.y, v.s = v.x + (g.x - v.x) * part, v.y + (g.y - v.y) * part, s
		if math.abs(v.s / g.s - 1) < 0.001 and (math.abs(v.x - g.x) + math.abs(v.y - g.y)) * g.s < 0.3 then
			self.view = copy(g)
		end
		self.dirty = true
	end
	if self.before then
		self.age = self.age + dt
		if self.age >= TURN then self.before = nil end
		self.dirty = true
	end
	self:look()
	local over = self.over
	self:ease(self.fades, self.map.areas, over and over.under, FADE, dt)
	self:ease(self.lifts, self.map.points, over and over.kind == 'point' and over.index, LIFT, dt)
	local lit
	for i, name in ipairs(CONTROLS) do if over and over.kind == name then lit = i end end
	self:ease(self.glow, CONTROLS, lit, LIFT, dt)
end

--- Light up number `lit`, which the cursor is over, and let the rest go out.
function Core:ease(levels, items, lit, speed, dt)
	for i in ipairs(items or {}) do
		local now, to = levels[i] or 0, lit == i and 1 or 0
		if now ~= to then
			now = now + (to - now) * (1 - math.exp(-speed * dt))
			if math.abs(now - to) < 0.02 then now = to end
			levels[i] = now
			self.dirty = true
		end
	end
end

--- How far one of the CONTROLS is lit, from 0 to 1.
function Core:glowing(control)
	for i, name in ipairs(CONTROLS) do if name == control then return self.glow[i] or 0 end end
end

--- How far the open map has come in over the one before it, from 0 to 1.
function Core:turned()
	return self.before and clamp(self.age / TURN, 0, 1) or 1
end

return Core

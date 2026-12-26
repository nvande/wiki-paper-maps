-- Draws what core.lua has decided, as OpenMW widgets.

local ui = require('openmw.ui')
local util = require('openmw.util')
local async = require('openmw.async')
local I = require('openmw.interfaces')

local v2 = util.vector2
local BAR = 30          -- height of the row of buttons
local GROW = 1.16       -- how much larger a town gets under the cursor,
local MOST = 1.9        -- and at most, where the map is so small that it couldn't be read otherwise
local READABLE = 13     -- height of a name in pixels
local FAINT = 0.5       -- how solid a place is that has no map to open, there or further in

local View = {}
View.__index = View

local function picture(texture, x, y, w, h, alpha)
	return {
		type = ui.TYPE.Image,
		props = {
			resource = I.UIToolkit.texture(texture.path, v2(texture.w, texture.h), v2(0, 0)),
			position = v2(util.round(x), util.round(y)),
			size = v2(util.round(x + w) - util.round(x), util.round(y + h) - util.round(y)),
			alpha = alpha,
		},
	}
end

--- How large a town gets under the cursor. A place that has no map to open stays as it is.
local function grown(p, scale)
	if not p.target then return 1 end
	return p.tag and math.max(GROW, math.min(MOST, READABLE / (p.tag.h * scale))) or GROW
end

--- `core` decides, `window` is the toolkit's.
function View.new(core, window)
	local self = setmetatable({ core = core, window = window }, View)
	local function button(e)
		I.UIToolkit.setCursorPos(e.position)
		return e.offset.x, e.offset.y, e.button
	end
	-- One clear sheet over the map takes every mouse event. With handlers on the pictures
	-- themselves, a drag that began on a town would never reach the map.
	self.catcher = {
		name = 'catcher',
		props = { relativeSize = v2(1, 1), propagateEvents = false },
		events = {
			mousePress = async:callback(function(e) core:press(button(e)) end),
			mouseMove = async:callback(function(e) core:move(button(e)) end),
			mouseRelease = async:callback(function(e) core:release(button(e)) end),
			focusLoss = async:callback(function() core:leave() end),
		},
	}
	self.sheet = ui.create { name = 'sheet', props = {}, content = ui.content { self.catcher } }
	self:layOut(window:getInnerSize())
	return self
end

function View:layOut(size)
	self.size = size
	self.sheet.layout.props = { position = v2(0, BAR), size = v2(size.x, math.max(1, size.y - BAR)) }
	self.core:resize(size.x, size.y - BAR)
	self:setBar()
end

--- The row of buttons: back, the way here, and the other maps of a town.
function View:setBar()
	local core, C, T = self.core, I.UIToolkit.Components, I.UIToolkit.Templates
	if not core.map then return end
	local row, buttons = {}, {}
	local function add(text, tooltip, onClick)
		local made = C.textButton { text = text, tooltip = tooltip, onClick = onClick }
		if not onClick then made:setDisabled(true) end
		row[#row + 1] = made.element
		buttons[#buttons + 1] = made.element
		row[#row + 1] = T.intervalH(4)
	end
	local function say(text)
		row[#row + 1] = { template = T.text(), props = { text = text } }
		row[#row + 1] = T.intervalH(4)
	end
	add('Back', 'The map before this one', core:canBack() and function() core:back() end or nil)
	row[#row + 1] = T.intervalH(8)
	local trail = core:trail()
	for i, map in ipairs(trail) do
		if i < #trail then
			add(map.title, nil, function() core:open(map.id) end)
			say('>')
		else
			row[#row + 1] = { template = T.header(), props = { text = map.title } }
		end
	end
	local set = core.map.set
	if set and #set > 1 then
		local at = 1
		for i, id in ipairs(set) do if id == core.map.id then at = i end end
		row[#row + 1] = T.intervalH(16)
		add('Previous', nil, function() core:turn(-1) end)
		say(at .. ' of ' .. #set)
		add('Next', nil, function() core:turn(1) end)
	end
	self:clearBar()
	self.buttons = buttons
	self.bar = ui.create {
		name = 'bar',
		type = ui.TYPE.Flex,
		props = { horizontal = true, autoSize = false, size = v2(self.size.x, BAR), arrange = ui.ALIGNMENT.Center },
		content = ui.content(row),
	}
	self.window:setContent(ui.content { self.bar, self.sheet })
end

--- The toolkit's deep destroy forgets the elements inside one, so each is named here.
function View:clearBar()
	for _, element in ipairs(self.buttons or {}) do I.UIToolkit.queueDestroy(element) end
	if self.bar then I.UIToolkit.queueDestroy(self.bar) end
	self.bar, self.buttons = nil, nil
end

function View:close()
	self:clearBar()
	I.UIToolkit.queueDestroy(self.sheet)
end

function View:draw()
	local core = self.core
	local map, out = core.map, {}
	if not map then return end
	local function sheet(of, view, alpha)
		local x, y = core:toView(0, 0, view)
		out[#out + 1] = picture(of.texture, x, y, of.width * view.s, of.height * view.s, alpha)
	end
	-- A town is a piece of its own on the sheet. Under the cursor it grows and its lit picture comes in over it.
	local function town(p, view, alpha, lift)
		local q = p.piece
		if not q then return end
		local still = q.still
		if not p.target and not (p.leads and core:get(p.leads)) then
			still, alpha = q.faint or still, alpha * FAINT
		end
		local k = 1 + (grown(p, view.s) - 1) * lift
		local x, y = core:toView(p.x + (q.x - p.x) * k, p.y + (q.y - p.y) * k, view)
		local w, h = q.w * k * view.s, q.h * k * view.s
		if x > core.w or y > core.h or x + w < 0 or y + h < 0 then return end
		if lift < 1 or not q.lit then out[#out + 1] = picture(still, x, y, w, h, alpha) end
		if lift > 0 and q.lit then out[#out + 1] = picture(q.lit, x, y, w, h, alpha * lift) end
	end
	if core.before then
		local fading = 1 - core:turned()
		sheet(core.before.map, core.before.view, fading)
		for _, p in ipairs(core.before.map.points or {}) do town(p, core.before.view, fading, 0) end
	end
	sheet(map, core.view, core:turned())
	local s = core.view.s
	for i, area in ipairs(map.areas or {}) do
		local lit = core.fades[i] or 0
		if lit > 0 and area.light then
			local l = area.light
			local x, y = core:toView(l.x, l.y)
			out[#out + 1] = picture(l.texture, x, y, l.w * s, l.h * s, lit)
		end
	end
	local lifts = core.lifts
	for i, p in ipairs(map.points or {}) do
		if (lifts[i] or 0) == 0 then town(p, core.view, core:turned(), 0) end
	end
	for i, p in ipairs(map.points or {}) do      -- raised ones lie over the others
		if (lifts[i] or 0) > 0 then town(p, core.view, core:turned(), lifts[i]) end
	end
	local marks = core.data.marks
	local over = core.over
	local px, py = core:playerOn(map)
	if px then
		local x, y = core:toView(px, py)
		out[#out + 1] = picture(marks.here, x - 13, y - 13, 26, 26, core:turned())
	end
	-- The way up, a scrap of paper that stays in the corner of every map but the outermost. It lights up like a town.
	local left, top, wide, high = core:corner()
	local lift = core:glowing('up')
	local function scrap(texture, alpha)
		local k = wide / (texture.w - 2 * marks.up.pad) * (1 + 0.05 * lift)
		local w, h = texture.w * k, texture.h * k
		out[#out + 1] = picture(texture, left + (wide - w) / 2, top + (high - h) / 2, w, h, alpha)
	end
	if core.way and lift < 1 then scrap(marks.up, 1) end
	if core.way and lift > 0 then scrap(marks.up_lit, lift) end
	-- The zoom, another scrap on the left: + and -, and a stone on the track between them.
	local side, head, across, tall, button, track = core:side()
	local small = across / (marks.zoom.w - 2 * marks.zoom.pad)
	local function lay(texture, y, alpha, larger)
		local w, h = texture.w * small * (larger or 1), texture.h * small * (larger or 1)
		if alpha > 0 then out[#out + 1] = picture(texture, side + (across - w) / 2, y - h / 2, w, h, alpha) end
	end
	lay(marks.zoom, head + tall / 2, 1)
	lay(marks.zoom_in, head + button, core:glowing('in'))
	lay(marks.zoom_out, head + tall - button, core:glowing('out'))
	local stone, held = head + tall - track - core:zoomed() * (tall - 2 * track), core:glowing('track')
	if held < 1 then lay(marks.stone, stone, 1, 1 + 0.12 * held) end
	lay(marks.stone_lit, stone, held, 1 + 0.12 * held)
	-- A town whose own name can be read needs no label.
	local tag = over and over.kind == 'point' and over.item.piece and over.item.tag
	local plain = over and (over.kind == 'in' or over.kind == 'out' or over.kind == 'track')      -- nor do + and -
	if over and core.cursor and not plain and not (tag and tag.h * s * grown(over.item, s) >= READABLE - 2) then
		-- Beside the cursor, on whichever side has room.
		local x, y = core.cursor.x, core.cursor.y
		local before, above = x > core.w * 0.75, y > core.h - 70
		local position = v2(util.round(x + (before and -14 or 20)), util.round(y + (above and -14 or 20)))
		if over.kind == 'up' then                -- over the scrap, not on it
			before, above, position = true, true, v2(util.round(left + wide), util.round(top - 8))
		end
		out[#out + 1] = {
			template = I.UIToolkit.Templates.box { padding = 6, background = 'solid' },
			props = {
				position = position,
				anchor = v2(before and 1 or 0, above and 1 or 0),
			},
			content = ui.content {
				{ template = I.UIToolkit.Templates.header(), props = { text = over.item.name } },
			},
		}
	end
	out[#out + 1] = self.catcher
	self.sheet.layout.content = ui.content(out)
	self.sheet:update()
	core.dirty = false
end

return View

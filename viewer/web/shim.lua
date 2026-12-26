-- A stand-in for the parts of OpenMW and the UI Toolkit that the atlas uses, so that the mod's
-- own scripts run unchanged on the testing page and in test_viewer.py. It is strict on purpose:
-- a property, event or module that the game doesn't have is an error here too.
--
-- HOST is given by whoever runs this: paint(id, json), destroy(id), log(kind, text), and `pictures`,
-- the set of textures that exist. `files`, if given, holds the other files that vfs.fileExists should find.
-- `stored`, if given, is a table that keeps what the mod stores, for the next start. SOURCES holds the mod's scripts by name.

local BORDER, HEADER = 4, 20    -- as in the toolkit's window.lua
local screen = { w = 1920, h = 1080 }
local I = {}
local queue = { update = {}, destroy = {}, events = {} }

local function fail(text, level) error(text, (level or 1) + 1) end

-- openmw.util ---------------------------------------------------------------

local V = {}
local function vector2(x, y)
	if type(x) ~= 'number' or type(y) ~= 'number' then fail('vector2 needs two numbers', 2) end
	if x ~= x or y ~= y then fail('vector2 was given something that is not a number', 2) end
	return setmetatable({}, { __index = function(_, k)
		if k == 'x' then return x elseif k == 'y' then return y elseif k == 'length' then return function() return math.sqrt(x * x + y * y) end end
		fail('a vector2 has no ' .. tostring(k), 2)
	end, __newindex = function() fail('vectors cannot be changed', 2) end,
	__add = V.add, __sub = V.sub, __mul = V.mul, __div = V.div, __eq = V.eq, __tostring = function() return '(' .. x .. ', ' .. y .. ')' end })
end
V.add = function(a, b) return vector2(a.x + b.x, a.y + b.y) end
V.sub = function(a, b) return vector2(a.x - b.x, a.y - b.y) end
V.mul = function(a, b) return vector2(a.x * b, a.y * b) end
V.div = function(a, b) return vector2(a.x / b, a.y / b) end
V.eq = function(a, b) return a.x == b.x and a.y == b.y end

local util = {
	vector2 = vector2,
	round = function(v) return math.floor(v + 0.5) end,
	clamp = function(v, lo, hi) return math.max(lo, math.min(hi, v)) end,
}

-- openmw.ui -----------------------------------------------------------------

local TYPE = { Widget = 'Widget', Text = 'Text', TextEdit = 'TextEdit', Window = 'Window', Image = 'Image', Flex = 'Flex', Container = 'Container' }
local base = 'position size relativePosition relativeSize anchor padding visible propagateEvents alpha inheritAlpha '
local function words(s)
	local out = {}
	for w in s:gmatch('%S+') do out[w] = true end
	return out
end
local PROPS = {
	Widget = words(base),
	Container = words(base),
	Image = words(base .. 'resource tileH tileV color'),
	Text = words(base .. 'autoSize text textSize textColor multiline wordWrap textAlignH textAlignV textShadow textShadowColor'),
	Flex = words(base .. 'horizontal autoSize align arrange'),
}
local VECTORS = words('position size relativePosition relativeSize anchor')
local EVENTS = words('keyPress keyRelease mouseMove mouseClick mouseDoubleClick mousePress mouseRelease focusGain focusLoss textInput')
local LAYOUT = words('type layer name props events content template external userData')

local elements, count = {}, 0

local function kind(layout)
	return layout.type or layout.template and layout.template.type or TYPE.Widget
end

local function examine(layout, where)
	for k in pairs(layout) do
		if not LAYOUT[k] then fail('a layout has no "' .. tostring(k) .. '" (' .. where .. ')', 0) end
	end
	local t = kind(layout)
	local allowed = PROPS[t] or fail('no widget type ' .. tostring(t), 0)
	for k, v in pairs(layout.props or {}) do
		if not allowed[k] then fail(t .. ' has no property "' .. tostring(k) .. '" (' .. where .. ')', 0) end
		if VECTORS[k] and (type(v) ~= 'table' or type(v.x) ~= 'number') then fail(k .. ' must be a vector2 (' .. where .. ')', 0) end
	end
	for k, v in pairs(layout.events or {}) do
		if not EVENTS[k] then fail('no event "' .. tostring(k) .. '" (' .. where .. ')', 0) end
		if type(v) ~= 'table' or not v.callback then fail(k .. ' must be wrapped in async:callback (' .. where .. ')', 0) end
	end
	if layout.content and not layout.content.isContent then fail('content must be made with ui.content (' .. where .. ')', 0) end
end

local function quote(s)
	return '"' .. tostring(s):gsub('[%c"\\]', function(c) return string.format('\\u%04x', c:byte()) end) .. '"'
end

local function json(v)
	local t = type(v)
	if t == 'number' then return string.format('%.4f', v) end
	if t == 'boolean' then return tostring(v) end
	if t == 'string' then return quote(v) end
	if v.isVector then return '[' .. json(v.x) .. ',' .. json(v.y) .. ']' end
	local out = {}
	if v[1] ~= nil or next(v) == nil then
		for _, q in ipairs(v) do out[#out + 1] = json(q) end
		return '[' .. table.concat(out, ',') .. ']'
	end
	for k, q in pairs(v) do out[#out + 1] = quote(k) .. ':' .. json(q) end
	return '{' .. table.concat(out, ',') .. '}'
end

local function pair(v) return { v.x, v.y } end

--- One widget as a plain table for the page, noting on the way who will answer its events.
local function flat(element, layout, path, parent)
	if layout.isElement then
		if not layout.layout then fail('a destroyed element is still in ' .. path, 0) end
		layout.holder = { element = element, path = parent }
		return { el = layout.id }
	end
	examine(layout, path .. (layout.name and ' ' .. layout.name or ''))
	element.nodes[path] = { layout = layout, parent = parent }
	local template = layout.template or {}
	local function prop(k)
		local v = (layout.props or {})[k]
		if v == nil then v = (template.props or {})[k] end
		return v
	end
	local out = { k = path, t = kind(layout), c = template.css or layout.css, name = layout.name }
	for short, k in pairs { p = 'position', rp = 'relativePosition', s = 'size', rs = 'relativeSize', a = 'anchor' } do
		local v = prop(k)
		if v then out[short] = pair(v) end
	end
	out.al, out.txt, out.sz = prop('alpha'), prop('text'), prop('textSize')
	out.hid = prop('visible') == false or nil
	out.row, out.mid = prop('horizontal'), prop('arrange') == 'Center' or nil
	out.fix = prop('autoSize') == false or nil
	if out.t == TYPE.Image then
		local r = prop('resource')
		if r then out.img, out.of = r.path, r.size and pair(r.size) or nil end
	end
	local children = {}
	for i, child in ipairs(layout.content or {}) do
		children[i] = flat(element, child, path .. '.' .. i, path)
	end
	if #children > 0 then out.ch = children end
	return out
end

local function paint(element)
	element.nodes = {}
	HOST.paint(element.id, json(flat(element, element.layout, 'w', nil)))
end

local Element = {}
Element.__index = Element
function Element:update()
	if not self.layout then fail('update of a destroyed element', 2) end
	paint(self)
end
function Element:destroy()
	if not self.layout then return end
	self.layout = nil
	elements[self.id] = nil
	HOST.destroy(self.id)
end

local ui = {
	TYPE = TYPE,
	ALIGNMENT = { Start = 'Start', Center = 'Center', End = 'End' },
	layers = setmetatable({ indexOf = function(name) return name == 'Windows' and 1 or nil end }, {
		__index = function(_, i) return i == 1 and { name = 'Windows', size = vector2(screen.w, screen.h) } or nil end }),
	content = function(list)
		local out = { isContent = true }
		for i, v in ipairs(list) do out[i] = v end
		return out
	end,
	create = function(layout)
		count = count + 1
		local e = setmetatable({ isElement = true, id = count, layout = layout }, Element)
		elements[count] = e
		paint(e)
		return e
	end,
	screenSize = function() return vector2(screen.w, screen.h) end,
	showMessage = function(text) HOST.log('message', text) end,
}

-- The UI Toolkit ------------------------------------------------------------

local textures = {}
local function texture(path, size, offset)
	local key = path .. tostring(size) .. tostring(offset)
	if not textures[key] then
		if not HOST.pictures[path] then HOST.log('error', 'no texture ' .. path) end
		textures[key] = { path = path, size = size, offset = offset }
	end
	return textures[key]
end

local callback = function(f) return { callback = f } end

local Templates = {
	text = function() return { type = TYPE.Text, css = 'text', props = { textSize = 16 } } end,
	header = function() return { type = TYPE.Text, css = 'header', props = { textSize = 16 } } end,
	intervalH = function(n) return { props = { size = vector2(n, 0) } } end,
	box = function() return { type = TYPE.Container, css = 'box' } end,
}

local Component = {}
Component.__index = Component
function Component:setDisabled(v)
	self.element.layout.template = { type = TYPE.Container, css = v and 'button off' or 'button' }
	self.disabled = v
	I.UIToolkit.queueUpdate(self.element)
	return self
end

local function textButton(opts)
	local self = setmetatable({}, Component)
	local pressed
	self.element = ui.create {
		name = 'button', template = { type = TYPE.Container, css = 'button' },
		content = ui.content { { template = Templates.text(), props = { text = opts.text } } },
		events = {
			mousePress = callback(function(e) pressed = e.button == 1 and not self.disabled end),
			mouseRelease = callback(function(e)
				if pressed and e.button == 1 and opts.onClick then
					pressed = false
					HOST.log('sound', 'menu click')
					return opts.onClick(e)
				end
			end),
		},
	}
	return self
end

local windows, focused = {}, nil

local function makeWindow(opts, handler)
	local W = { handler = handler }
	local body = ui.create { name = 'body', template = { css = 'body' }, props = {}, content = ui.content {} }
	local root, drag
	local function grab(how)
		return {
			mousePress = callback(function(e) drag = { how = how, at = e.position, p = root.layout.props.position, s = root.layout.props.size } end),
			mouseMove = callback(function(e)
				if not drag then return end
				local d, props = e.position - drag.at, root.layout.props
				if drag.how == 'move' then
					props.position = vector2(util.clamp(drag.p.x + d.x, 0, math.max(0, screen.w - props.size.x)), util.clamp(drag.p.y + d.y, 0, math.max(0, screen.h - props.size.y)))
					root:update()
				else
					W:setSize(vector2(util.clamp(drag.s.x + d.x, opts.minSize.x, screen.w - props.position.x), util.clamp(drag.s.y + d.y, opts.minSize.y, screen.h - props.position.y)))
				end
			end),
			mouseRelease = callback(function() drag = nil end),
		}
	end
	root = ui.create {
		layer = 'Windows', name = 'window', template = { css = 'window' },
		props = { position = opts.position, size = opts.size },
		content = ui.content {
			{ name = 'title', template = { css = 'title' }, props = {}, content = ui.content { { template = Templates.header(), props = { text = opts.title } } }, events = grab('move') },
			body,
			{ name = 'corner', template = { css = 'corner' }, props = {}, events = opts.resizing and grab('size') or nil },
		},
	}
	W.element = root
	function W:getInnerSize()
		local s = root.layout.props.size
		return vector2(s.x - 4 * BORDER, s.y - 4 * BORDER - HEADER)
	end
	function W:setContent(content)
		body.layout.content = content
		I.UIToolkit.queueUpdate(body)
	end
	function W:getSize() return root.layout.props.size end
	function W:setSize(size)
		root.layout.props.size = size
		root:update()
		handler:onResized(W:getInnerSize())
	end
	return W
end

local function nothing() end
local WindowHandler = {}
WindowHandler.__index = WindowHandler
for name in pairs(words('onOpened onClosed onResized onFrame onControllerButtonPress onControllerButtonRepeat onKeyboardButtonPress onKeyboardButtonRepeat onFocusGained onFocusLost getFocusedScrollable getMinSize getStorageSuffix getDefaultStorage getCustomSaveData')) do
	WindowHandler[name] = nothing
end
function WindowHandler.new(self) return setmetatable({}, self) end

local function class(parent)
	local c = {}
	c.__index = c
	return setmetatable(c, { __index = parent })
end

I.UIToolkit = {
	version = 5,
	Templates = Templates,
	Components = { textButton = textButton },
	texture = texture,
	setCursorPos = nothing,
	queueUpdate = function(e) queue.update[#queue.update + 1] = e end,
	queueDestroy = function(e, deep) queue.destroy[#queue.destroy + 1] = { e, deep } end,
	WindowManager = {
		register = function(id, opts) windows[id] = { opts = opts } end,
		isOpen = function(id) return windows[id] ~= nil and windows[id].window ~= nil end,
		open = function(id)
			local w = windows[id] or fail('no window ' .. id, 2)
			if w.window then return w.window end
			w.opts.size = vector2(math.min(w.size and w.size.x or w.opts.size.x, screen.w), math.min(w.size and w.size.y or w.opts.size.y, screen.h))
			w.window = makeWindow(w.opts, w.opts.handler)
			focused = w
			w.opts.handler:onOpened(w.window)
			return w.window
		end,
		close = function(id)
			local w = windows[id]
			if not w or not w.window then return end
			w.opts.handler:onClosed()
			w.size = w.window:getSize()
			queue.destroy[#queue.destroy + 1] = { w.window.element, true }
			w.window, focused = nil, nil
		end,
		getCenterPositionForSize = function(size)
			return vector2(math.max(0, (screen.w - size.x) / 2), math.max(0, (screen.h - size.y) / 2))
		end,
	},
}

-- Everything else -----------------------------------------------------------

local mode
I.UI = {
	getMode = function() return mode end,
	setMode = function(new)
		local old = mode
		mode = new
		if old ~= new then queue.events[#queue.events + 1] = { 'UiModeChanged', { oldMode = old, newMode = new } } end
	end,
}
local defaults, stored = {}, HOST.stored or {}
I.Settings = {
	registerPage = function(o) if not (o.key and o.l10n and o.name) then fail('a settings page needs key, l10n and name', 2) end end,
	registerGroup = function(o)
		if not (o.key and o.page and o.l10n and o.name and o.permanentStorage ~= nil) then fail('a settings group lacks something', 2) end
		defaults[o.key] = {}
		for _, s in ipairs(o.settings) do defaults[o.key][s.key] = s.default end
	end,
}

local player = { cell = { isExterior = true }, position = vector2(0, 0) }
local modules = {
	['openmw.ui'] = ui,
	['openmw.util'] = util,
	['openmw.async'] = { callback = function(_, f) return callback(f) end },
	['openmw.interfaces'] = I,
	['openmw.self'] = player,
	['openmw.input'] = { KEY = { Backspace = 42 }, CONTROLLER_BUTTON = { A = 0, B = 1 } },
	['openmw.ambient'] = { playSound = function(name) HOST.log('sound', name) end },
	['openmw.storage'] = { playerSection = function(key)
		return {
			get = function(_, k)
				local v = (stored[key] or {})[k]
				if v == nil then v = (defaults[key] or {})[k] end
				if type(v) ~= 'table' then return v end
				return setmetatable({}, { __index = v, __newindex = function() fail('what is stored cannot be changed', 2) end })
			end,
			set = function(_, k, v)
				local kept = v
				if type(v) == 'table' then
					kept = {}
					for n, q in pairs(v) do
						if type(q) == 'table' or type(q) == 'function' then fail('the stand-in stores only plain values', 2) end
						kept[n] = q
					end
				end
				stored[key] = stored[key] or {}
				stored[key][k] = kept
			end,
		}
	end },
	['openmw.vfs'] = { fileExists = function(name)
		if type(name) ~= 'string' then fail('fileExists needs a path', 2) end
		return HOST.files ~= nil and HOST.files[name] == true
	end },
	['scripts.UIToolkit.class'] = class,
	['scripts.UIToolkit.window_handler'] = WindowHandler,
}

-- The game's scripts have no io, os, debug or load.
local env = {}
for name in pairs(words('assert error ipairs next pairs pcall print select tonumber tostring type unpack xpcall setmetatable getmetatable math string table')) do env[name] = _G[name] end
env.print = function(...)
	local out = {}
	for i = 1, select('#', ...) do out[i] = tostring((select(i, ...))) end
	HOST.log('print', table.concat(out, ' '))
end
env.require = function(name)
	if modules[name] == nil then
		if not SOURCES[name] then fail('module not found: ' .. name, 2) end
		modules[name] = assert(load(SOURCES[name], '@' .. name:gsub('^scripts%.TamrielAtlas%.', '') .. '.lua', 't', env))()
	end
	return modules[name]
end

local function safely(f, ...)
	local args = { ... }
	local ok, err = xpcall(function() return f(args[1], args[2], args[3], args[4]) end, function(e) return debug and debug.traceback and debug.traceback(tostring(e), 2) or tostring(e) end)
	if not ok then HOST.log('error', err) end
	return ok and err or nil
end

local script

GAME = {}

function GAME.start()
	safely(function()
		script = env.require('scripts.TamrielAtlas.player')
		if script.interfaceName then I[script.interfaceName] = script.interface end
	end)
end

function GAME.screen(w, h) screen.w, screen.h = w, h end

function GAME.player(x, y, outside)
	player.cell, player.position = { isExterior = outside }, vector2(x * 8192, y * 8192)
end

function GAME.frame(dt)
	safely(function()
		local events = queue.events
		queue.events = {}
		for _, e in ipairs(events) do
			local f = script.eventHandlers[e[1]]
			if f then f(e[2]) end
		end
		if focused then focused.opts.handler:onFrame(dt) end
		local gone, changed = queue.destroy, queue.update
		queue.destroy, queue.update = {}, {}
		for _, q in ipairs(gone) do
			q[1]:destroy()      -- `deep` reaches no further in the real toolkit either
		end
		local done = {}
		for _, e in ipairs(changed) do
			if e.layout and not done[e] then done[e] = true; e:update() end
		end
	end)
end

function GAME.key(code, symbol)
	safely(function()
		if symbol == 'escape' then return I.UI.setMode() end
		if focused then focused.opts.handler:onKeyboardButtonPress(code) end
		script.engineHandlers.onKeyPress { code = code, symbol = symbol }
	end)
end

function GAME.wheel(v)
	safely(function() if mode then script.engineHandlers.onMouseWheel(v, 0) end end)
end

--- A mouse event on a widget, passed up to its parents as the game does it. `corner(id, path)` gives a widget's corner.
function GAME.mouse(id, path, name, x, y, button, corner)
	safely(function()
		local element = elements[id]
		while element do
			local node = element.nodes[path]
			if not node then return end
			local layout, on = node.layout, true
			local f = (layout.events or {})[name]
			if f then
				local left, top = corner(element.id, path)
				local arg = name:sub(1, 5) == 'mouse' and { position = vector2(x, y), offset = vector2(x - left, y - top), button = button } or nil
				on = f.callback(arg, layout) == true
			end
			if not on or (layout.props or {}).propagateEvents == false then return end
			if node.parent then
				path = node.parent
			elseif element.holder then
				element, path = element.holder.element, element.holder.path
			else
				return
			end
		end
	end)
end

function GAME.count()
	local n = 0
	for _ in pairs(elements) do n = n + 1 end
	return n
end

function GAME.core() return script.interface.core end

function GAME.isOpen() return script ~= nil and script.interface.isOpen() end

function GAME.go(id)
	safely(function()
		if not script.interface.isOpen() then script.interface.open() end
		script.interface.core:open(id)
	end)
end

--- What the page's read-out shows.
function GAME.state()
	local core = script and script.interface.core
	if not core or not core.map then return '{}' end
	local out = { map = core.map.id, x = core.view.x, y = core.view.y, s = core.view.s, w = core.w, h = core.h }
	if core.cursor then
		out.cx, out.cy = core:toSheet(core.cursor.x, core.cursor.y)
	end
	if core.over then out.over, out.kind, out.target = core.over.item.name, core.over.kind, core.over.target end
	return json(out)
end

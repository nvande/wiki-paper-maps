-- Opens the atlas in the game: the key, the window, and where the player is.

local ui = require('openmw.ui')
local util = require('openmw.util')
local input = require('openmw.input')
local ambient = require('openmw.ambient')
local storage = require('openmw.storage')
local player = require('openmw.self')
local vfs = require('openmw.vfs')
local I = require('openmw.interfaces')

local Core = require('scripts.TamrielAtlas.core')
local data = require('scripts.TamrielAtlas.data')
if vfs.fileExists('scripts/TamrielAtlas/split.lua') then       -- it came as several downloads, and not all may be here
	data = require('scripts.TamrielAtlas.parts')(data, require('scripts.TamrielAtlas.split'), vfs.fileExists)
end

local v2 = util.vector2
local WINDOW, SETTINGS, CELL = 'tamriel-atlas', 'SettingsPlayerTamrielAtlas', 8192

I.Settings.registerPage {
	key = 'TamrielAtlas', l10n = 'TamrielAtlas', name = 'PageName', description = 'PageDescription',
}
I.Settings.registerGroup {
	key = SETTINGS, page = 'TamrielAtlas', l10n = 'TamrielAtlas', name = 'GroupName', permanentStorage = true,
	settings = {
		{ key = 'openKey', renderer = 'textLine', name = 'OpenKeyName', description = 'OpenKeyDescription', default = 'n' },
	},
}
local settings = storage.playerSection(SETTINGS)
local memory = storage.playerSection('TamrielAtlasMemory')      -- outlasts the game, whether it is saved or not

local view
local core = Core.new(data, {
	opened = function()
		ambient.playSound('book page')
		if view then view:setBar() end
	end,
})

--- Indoors the last place under the open sky still counts.
local function findPlayer()
	local cell = player.cell
	if cell and cell.isExterior then
		core:setPlayer(player.position.x / CELL, player.position.y / CELL)
	end
end

local function setUp()
	local View = require('scripts.TamrielAtlas.view')
	local Handler = require('scripts.UIToolkit.class')(require('scripts.UIToolkit.window_handler'))

	function Handler:onOpened(window)
		findPlayer()
		core.before, core.map = nil, nil
		view = View.new(core, window)       -- first, as a view can only be restored once the size of the window is known
		if not core:restore(memory:get('last')) then core:show(core:home()) end
	end

	function Handler:onClosed()
		memory:set('last', core:remember())
		if view then view:close() end
		view = nil
		core.cursor, core.over, core.held = nil, nil, nil
	end

	function Handler:onResized(size)
		if view then view:layOut(size) end
	end

	function Handler:onFrame(dt)
		if not view then return end
		findPlayer()
		core:update(dt)
		if core.dirty then view:draw() end
	end

	function Handler:onKeyboardButtonPress(key)
		if key == input.KEY.Backspace then core:back() end
	end

	function Handler:onControllerButtonPress(button)
		if button == input.CONTROLLER_BUTTON.B then core:up() end
	end

	local layer = ui.layers[ui.layers.indexOf('Windows')].size
	local size = v2(util.round(layer.x * 0.86), util.round(layer.y * 0.9))
	I.UIToolkit.WindowManager.register(WINDOW, {
		title = 'Tamriel Atlas',
		handler = Handler,
		size = size,
		position = I.UIToolkit.WindowManager.getCenterPositionForSize(size),
		minSize = v2(520, 360),
		draggable = true,
		resizing = true,
	})
end

local ready = false

local function isOpen()
	return ready and I.UIToolkit.WindowManager.isOpen(WINDOW)
end

local function close()
	if isOpen() then I.UIToolkit.WindowManager.close(WINDOW, true) end
end

local function open()
	if not I.UIToolkit then
		ui.showMessage('Tamriel Atlas needs the UI Toolkit mod.')
		return
	end
	if not ready then
		setUp()
		ready = true
	end
	I.UI.setMode('Interface', { windows = {} })
	I.UIToolkit.WindowManager.open(WINDOW)
end

return {
	interfaceName = 'TamrielAtlas',
	interface = { version = 1, core = core, open = open, close = close, isOpen = isOpen },
	engineHandlers = {
		onKeyPress = function(key)
			local wanted = settings:get('openKey') or 'n'
			if key.symbol ~= string.lower(wanted) then return end
			if isOpen() then
				close()
				I.UI.setMode()
			elseif I.UI.getMode() == nil then
				open()
			end
		end,
		onMouseWheel = function(vertical)
			if isOpen() and core.cursor then core:wheel(vertical) end
		end,
	},
	eventHandlers = {
		UiModeChanged = function(e)
			if e.newMode ~= 'Interface' then close() end
		end,
	},
}

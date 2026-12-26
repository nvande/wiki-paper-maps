-- The atlas as several downloads: the base file knows every map, and this takes out what belongs to a part that isn't
-- installed, so that nothing lights up or opens that isn't there. bundle.py writes `split`; without it the atlas is whole.
--
-- `split.parts` holds for each part a file to know it by (`mark`), the ids of its `maps`, and the places it adds to maps
-- of the base file (`places`, by map and name). Those maps have gaps in the drawing where the names go, so without the
-- part there is another picture of them, `alone`. `split.homes` says which map a town belongs to if its usual one is missing.

--- `there(path)` tells whether a file exists. Changes `data` and returns it.
return function(data, split, there)
	local maps = data.maps
	for _, part in pairs(split.parts) do
		if not there(part.mark) then
			for _, id in ipairs(part.maps) do maps[id] = nil end
			for id, names in pairs(part.places) do
				local gone, kept = {}, {}
				for _, name in ipairs(names) do gone[name] = true end
				for _, p in ipairs(maps[id] and maps[id].points or {}) do
					if not gone[p.name] then kept[#kept + 1] = p end
				end
				if maps[id] then maps[id].points, maps[id].texture = kept, part.alone[id] or maps[id].texture end
			end
		end
	end
	for id, map in pairs(maps) do
		if map.parent and not maps[map.parent] then map.parent = split.homes[id] or data.root end
		for _, p in ipairs(map.points or {}) do
			if p.target and not maps[p.target] then p.target = nil end
		end
		-- Land that leads nowhere is no area any more. The others keep their numbers, which the grid goes by.
		local shut = {}
		for n, area in ipairs(map.areas or {}) do
			if area.target and not maps[area.target] then shut[n], area.target = true, nil end
		end
		if map.grid and next(shut) then
			for _, row in ipairs(map.grid.rows) do
				for i = 2, #row, 2 do
					if shut[row[i]] then row[i] = 0 end
				end
			end
		end
	end
	return data
end

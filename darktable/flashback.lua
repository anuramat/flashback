-- flashback in darktable's lighttable: a panel that orders and groups the shown images
-- by what `flashback` has stored for their photos, and image information fields with a photo's
-- focus and exposure; see docs/panel.md
--
-- needs darktable's sort order "script", and @flashback@ and @jq@ replaced by the two commands
local dt = require "darktable"

local function quote(s) return "'" .. s:gsub("'", "'\\''") .. "'" end
local function file(img) return img.path .. "/" .. img.filename end

-- runs a flashback command on the files of the images; the jq filter prints lines of
-- tab-separated fields, the last of them a file, and each(fields, images of that file) gets them
local function flashback(command, filter, images, each)
  local of, list = {}, os.tmpname()
  local paths = io.open(list, "w")
  for _, img in ipairs(images) do
    local name = file(img)
    if not of[name] then
      of[name] = {}
      paths:write(name, "\n")
    end
    table.insert(of[name], img)
  end
  paths:close()
  local lines = io.popen(("@flashback@ %s - <%s | @jq@ -r %s"):format(command, list, quote(filter)))
  for line in lines:lines() do
    local fields = {}
    for field in line:gmatch("[^\t]+") do fields[#fields + 1] = field end
    each(fields, of[fields[#fields]])
  end
  lines:close()
  os.remove(list)
end

-- shows the collection in the order in which a flashback command lists its files
local function order(command, filter)
  local images = {}
  flashback(command, filter, dt.collection, function(_, of_file)
    table.move(of_file, 1, #of_file, #images + 1, images)
  end)
  dt.gui.libs.filtering.script_order(images)
end

-- what is stored for a photo as one number: name, where `info` prints it, how to show it
local numbers = {
  { "focus", ".focus", "%.0f", 1 },
  { "clipped highlights", ".exposure.clip_high", "%.1f%%", 100 },
  { "clipped shadows", ".exposure.clip_low", "%.1f%%", 100 },
  { "median brightness", ".exposure.median", "%.2f", 1 },
}

local keys = dt.new_widget("combobox") { label = "sort by" }
local row = '.[] | select(.focus and .exposure) | "' -- the numbers of a photo, then its file
local stored, asked = {}, nil -- file -> the numbers of a scanned photo; the file asked about last
for i, number in ipairs(numbers) do
  keys[i] = number[1]
  row = row .. "\\(" .. number[2] .. ")\\t"
  dt.gui.libs.metadata_view.register_info(number[1], function(img)
    local name = file(img)
    if not stored[name] and name ~= asked then
      asked = name
      flashback("info --no-faces", row ..'\\(.path)"', { img }, function(fields) stored[name] = fields end)
    end
    return stored[name] and number[3]:format(stored[name][i] * number[4]) or "-"
  end)
end
keys[#numbers + 1] = "similarity"
keys.selected = 1

-- the highest number first, or similar photos next to each other
local function sort()
  local number = numbers[keys.selected]
  if number then
    order("info --no-faces", ("map(select(%s)) | sort_by(%s) | reverse | .[].path"):format(number[2], number[2]))
  else
    order("clusters", ".leaves[]")
  end
end

local query = dt.new_widget("entry") { placeholder = "what the photos show" }
local function search() order("search " .. quote(query.text), ".results[].path") end

-- the images most similar to the selected ones first: to all of them, or with "--nearest " to any
local function similar(flags)
  return function()
    local to = {}
    for _, img in ipairs(dt.gui.selection()) do to[#to + 1] = "--to " .. quote(file(img)) end
    order("similar " .. flags .. table.concat(to, " "), ".results[].path")
  end
end

-- groups each burst among the selected images, its best shot leading the group
local function group_bursts()
  local leader = {} -- burst -> an image of its best shot, which the filter prints first
  local filter = '.bursts | to_entries[] | .value.best as $best'
    .. ' | "\\(.key)\\t\\($best, (.value.frames[].path | select(. != $best)))"'
  flashback("bursts", filter, dt.gui.selection(), function(fields, images)
    for _, img in ipairs(images) do
      img:group_with(leader[fields[1]]) -- with nothing: a group of its own
      leader[fields[1]] = leader[fields[1]] or img
    end
  end)
  dt.gui.libs.collect.filter(dt.gui.libs.collect.filter()) -- reloads: the lighttable shows the groups
end

-- while it runs, what a button does is one of darktable's background jobs, as an import is
local function button(label, tooltip, clicked)
  return dt.new_widget("button") {
    label = label,
    tooltip = tooltip,
    clicked_callback = function()
      local job = dt.gui.create_job("flashback: " .. label)
      local ok, err = pcall(clicked)
      job.valid = false
      assert(ok, err)
    end,
  }
end

dt.register_lib("flashback", "flashback", true, false,
  { [dt.gui.views.lighttable] = { "DT_UI_CONTAINER_PANEL_RIGHT_CENTER", 0 } },
  dt.new_widget("box") {
    orientation = "vertical",
    keys,
    button("sort", "show the images in this order, the highest first", sort),
    query,
    button("search", "show the images in the order of how well they match the text", search),
    button("similar to all selected",
      "show the images in the order of how similar they are to the selected ones on average", similar("")),
    button("similar to any selected",
      "show the images in the order of how similar they are to the nearest selected one", similar("--nearest ")),
    button("group bursts", "group each burst among the selected images, its best shot leading", group_bursts),
  })

-- flashback in darktable's lighttable: a panel that orders and groups the shown images
-- by what `flashback` has stored for their photos, and image information fields with a photo's
-- focus, shake and exposure; see docs/panel.md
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
  { "shake", ".shake", "%.2f", 1 },
  { "clipped highlights", ".exposure.clip_high", "%.1f%%", 100 },
  { "clipped shadows", ".exposure.clip_low", "%.1f%%", 100 },
  { "median brightness", ".exposure.median", "%.2f", 1 },
}

local keys = dt.new_widget("combobox") { label = "sort by" }
local row = '.[] | select(.focus and .shake and .exposure) | "' -- the numbers of a photo, then its file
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

local colours = { "red", "yellow", "green", "blue", "purple" } -- the colour labels, as an image has them

-- a grid of toggles: a column for each colour label, a row of those to be like and one of those to be unlike
local function column(widgets)
  widgets.orientation = "vertical"
  return dt.new_widget("box")(widgets)
end
local function titled(title) return dt.new_widget("label") { label = title, halign = "start" } end
local like, unlike = {}, {}
local columns = { column { titled(""), titled("like"), titled("unlike") } }
for i, colour in ipairs(colours) do
  like[i] = dt.new_widget("check_button") {
    tooltip = "the examples are the images with a ticked colour label; with none ticked, the selected images",
  }
  unlike[i] = dt.new_widget("check_button") { tooltip = "the images with a ticked colour label count against" }
  columns[i + 1] = column { titled(colour), like[i], unlike[i] }
end
local labels = dt.new_widget("box")(columns)
labels.orientation = "horizontal" -- set once it has them, the columns share the width

-- the colour labels that are ticked in the row
local function ticked(row)
  local labels = {}
  for i, colour in ipairs(colours) do
    if row[i].value then labels[#labels + 1] = colour end
  end
  return labels
end

-- whether the image has one of the colour labels
local function has(img, labels)
  for _, colour in ipairs(labels) do
    if img[colour] then return true end
  end
end

local listed = {} -- film roll id -> its images, kept: darktable takes half a millisecond to give each

-- the images of the film rolls of the shown images: a filter may hide some
local function rolls()
  local images, seen = {}, {}
  for _, shown in ipairs(dt.collection) do
    local film = shown.film
    if not seen[film.id] then
      seen[film.id] = true
      if not listed[film.id] or #listed[film.id] ~= #film then
        listed[film.id] = {}
        for i = 1, #film do listed[film.id][i] = film[i] end
      end
      table.move(listed[film.id], 1, #film, #images + 1, images)
    end
  end
  return images
end

-- the images most similar to the examples first: to all of them, or with "--nearest " to any
local function similar(flags)
  return function()
    local liked, disliked = ticked(like), ticked(unlike)
    local to, against, references = #liked == 0 and dt.gui.selection() or {}, {}, {}
    if #liked + #disliked > 0 then
      for _, img in ipairs(rolls()) do
        if has(img, liked) then to[#to + 1] = img elseif has(img, disliked) then against[#against + 1] = img end
      end
    end
    if #to == 0 then return dt.print("flashback: no examples") end
    for _, img in ipairs(to) do references[#references + 1] = "--to " .. quote(file(img)) end
    for _, img in ipairs(against) do references[#references + 1] = "--unlike " .. quote(file(img)) end
    order("similar " .. flags .. table.concat(references, " "), ".results[].path")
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
    labels,
    button("similar to all", "show the images in the order of how similar they are to the examples on average",
      similar("")),
    button("similar to any", "show the images in the order of how similar they are to the nearest example",
      similar("--nearest ")),
    button("group bursts", "group each burst among the selected images, its best shot leading", group_bursts),
  })

-- SPDX-FileCopyrightText: 2026 Intel Corporation
-- SPDX-License-Identifier: Apache-2.0

function CodeBlock(block)
    if block.classes:includes("svs-html-table") then
        return pandoc.RawBlock("html", block.text)
    end
end

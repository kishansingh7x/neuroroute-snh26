import { Fragment, type ReactNode } from "react";

/**
 * Renders the small Markdown subset models actually emit (paragraphs, `#` headings, `-`/`1.` lists,
 * `| a | b |` tables, **bold**, `code`) as React elements. No HTML is injected, so model output cannot run markup.
 */
export function AnswerText({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  let table: string[][] | null = null;

  const flushTable = () => {
    if (!table) return;
    const [head, ...body] = table;
    blocks.push(
      <div key={`t${blocks.length}`} className="my-2 overflow-x-auto instrument-scroll">
        <table className="w-full border-collapse text-left text-[13px]">
          <thead>
            <tr className="border-b border-(--color-rule-2) text-(--color-ink-2)">
              {head.map((cell, i) => (
                <th key={i} className="px-2 py-1 font-medium">
                  {inline(cell)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {body.map((row, r) => (
              <tr key={r} className="border-b border-(--color-rule) align-top">
                {row.map((cell, i) => (
                  <td key={i} className="px-2 py-1">
                    {inline(cell)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>,
    );
    table = null;
  };

  const flushList = () => {
    if (!list) return;
    const Tag = list.ordered ? "ol" : "ul";
    blocks.push(
      <Tag
        key={`l${blocks.length}`}
        className={`my-1.5 pl-5 ${list.ordered ? "list-decimal" : "list-disc"} marker:text-(--color-muted)`}
      >
        {list.items.map((item, i) => (
          <li key={i} className="my-0.5">
            {inline(item)}
          </li>
        ))}
      </Tag>,
    );
    list = null;
  };

  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    if (/^\s*\|.*\|\s*$/.test(line)) {
      flushList();
      const cells = line.trim().slice(1, -1).split("|").map((c) => c.trim());
      if (!cells.every((c) => /^:?-{3,}:?$/.test(c))) (table ??= []).push(cells);
      continue;
    }
    flushTable();
    const bullet = /^\s*[-*•]\s+(.*)$/.exec(line);
    const numbered = /^\s*\d+[.)]\s+(.*)$/.exec(line);
    if (bullet || numbered) {
      const ordered = Boolean(numbered);
      if (list && list.ordered !== ordered) flushList();
      list ??= { ordered, items: [] };
      list.items.push((bullet ?? numbered)![1]);
      continue;
    }
    flushList();
    if (!line.trim()) continue;
    const heading = /^#{1,6}\s+(.*)$/.exec(line);
    blocks.push(
      heading ? (
        <p key={`h${blocks.length}`} className="mt-2 font-medium first:mt-0">
          {inline(heading[1])}
        </p>
      ) : (
        <p key={`p${blocks.length}`} className="my-1.5 first:mt-0 last:mb-0">
          {inline(line)}
        </p>
      ),
    );
  }
  flushList();
  flushTable();
  return <>{blocks}</>;
}

function inline(text: string): ReactNode {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={i} className="font-medium text-(--color-ink)">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code key={i} className="font-mono-tabular bg-(--color-paper-3) px-1 text-[13px]">
          {part.slice(1, -1)}
        </code>
      );
    }
    return <Fragment key={i}>{part}</Fragment>;
  });
}

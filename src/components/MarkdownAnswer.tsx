import React from "react";
import ReactMarkdown from "react-markdown";

interface Props {
  content: string;
  onCitationClick: (sourceNum: number) => void;
}

export const MarkdownAnswer: React.FC<Props> = ({ content, onCitationClick }) => {
  const formatted = content.replace(/\[Source\s+(\d+)\]/gi, "[Source $1](#source-$1)");

  return (
    <div className="prose prose-invert prose-sm max-w-none leading-relaxed">
      <ReactMarkdown
        components={{
          a: ({ href, children }) => {
            if (href?.startsWith("#source-")) {
              const num = Number(href.replace("#source-", ""));
              return (
                <button
                  type="button"
                  onClick={() => onCitationClick(num)}
                  className="mx-0.5 inline-flex items-center rounded bg-indigo-500/20 px-1.5 py-0.5 text-xs font-semibold text-indigo-300 ring-1 ring-indigo-400/40 hover:bg-indigo-500/35"
                >
                  {children}
                </button>
              );
            }
            return (
              <a href={href} target="_blank" rel="noreferrer" className="text-sky-400 underline">
                {children}
              </a>
            );
          },
        }}
      >
        {formatted}
      </ReactMarkdown>
    </div>
  );
};
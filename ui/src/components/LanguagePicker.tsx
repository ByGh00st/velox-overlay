import { useEffect, useMemo, useRef, useState } from "react";
import { Check, ChevronDown, Search } from "lucide-react";
import type { LanguageEntry } from "../types/ipc";
import type { UiLang } from "../i18n";

interface LanguagePickerProps {
  id: string;
  value: string;
  languages: LanguageEntry[];
  uiLang: UiLang;
  searchPlaceholder: string;
  noResultsLabel: string;
  onSelect: (code: string) => void;
}

export function LanguagePicker({
  id,
  value,
  languages,
  uiLang,
  searchPlaceholder,
  noResultsLabel,
  onSelect,
}: LanguagePickerProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const rootRef = useRef<HTMLDivElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);

  const selected = languages.find((language) => language.code === value);
  const visibleLanguages = useMemo(() => {
    const normalize = (text: string) =>
      text.toLowerCase().normalize("NFD").replace(/\p{Diacritic}/gu, "");
    const normalizedQuery = normalize(query.trim());
    if (!normalizedQuery) return languages;
    return languages.filter((language) =>
      [language.name_tr, language.name_en, language.native_name, language.code]
        .some((part) => normalize(part).includes(normalizedQuery)),
    );
  }, [languages, query]);

  useEffect(() => {
    if (!open) return;
    searchRef.current?.focus();
    const closeOnOutsideClick = (event: MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", closeOnOutsideClick);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("mousedown", closeOnOutsideClick);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [open]);

  const label = (language: LanguageEntry) =>
    `${uiLang === "en" ? language.name_en : language.name_tr} (${language.native_name})`;

  return (
    <div className="language-picker" ref={rootRef}>
      <button
        id={id}
        type="button"
        className="select-input language-picker-trigger"
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => {
          setOpen((wasOpen) => !wasOpen);
          setQuery("");
        }}
      >
        <span>{selected ? label(selected) : value}</span>
        <ChevronDown size={16} aria-hidden="true" />
      </button>
      {open && (
        <div className="language-picker-menu">
          <label className="language-picker-search">
            <Search size={15} aria-hidden="true" />
            <input
              ref={searchRef}
              type="search"
              value={query}
              placeholder={searchPlaceholder}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
          <div className="language-picker-options" role="listbox" aria-labelledby={id}>
            {visibleLanguages.length === 0 ? (
              <div className="language-picker-empty">{noResultsLabel}</div>
            ) : (
              visibleLanguages.map((language) => (
                <button
                  key={language.code}
                  type="button"
                  role="option"
                  aria-selected={value === language.code}
                  className={`language-picker-option ${value === language.code ? "selected" : ""}`}
                  onClick={() => {
                    onSelect(language.code);
                    setOpen(false);
                    setQuery("");
                  }}
                >
                  <span>{label(language)}</span>
                  {value === language.code && <Check size={15} aria-hidden="true" />}
                </button>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
}

# Importujemy bibliotekę do tworzenia okien graficznych.
import tkinter as tk
# Importujemy gotowe kontrolki i okna komunikatów.
from tkinter import ttk, messagebox
# Importujemy bibliotekę do odczytywania plików CSV.
import csv
# Importujemy narzędzie do pracy ze ścieżkami plików.
from pathlib import Path
# Importujemy bibliotekę do obliczania średnich.
import statistics
# Importujemy bibliotekę do operacji na tablicach danych.
import pandas as pd
# Importujemy narzędzie do kodowania kategorii i trenowania modelu.
from sklearn.compose import ColumnTransformer
# Importujemy algorytm losowego lasu do przewidywania cen.
from sklearn.ensemble import RandomForestRegressor
# Importujemy metodę oceny błędu prognozy.
from sklearn.metrics import mean_absolute_error
# Importujemy metodę podziału danych na treningowe i testowe.
from sklearn.model_selection import train_test_split
# Importujemy kodowanie marek i paliw na wartości numeryczne.
from sklearn.preprocessing import OneHotEncoder
# Importujemy narzędzie łączące przygotowanie danych z modelem.
from sklearn.pipeline import Pipeline

# Ustalamy katalog, w którym znajduje się program.
KATALOG = Path(__file__).resolve().parent
# Ustalamy nazwę pliku z rzeczywistymi danymi samochodów.
PLIK_DANYCH = KATALOG / "samochody.csv"
# Określamy wymagane kolumny w pliku CSV.
KOLUMNY = ["marka", "rok", "przebieg", "moc", "paliwo", "cena"]
# Ustalamy pola używane jako dane wejściowe modelu.
CECHY = ["marka", "rok", "przebieg", "moc", "paliwo"]
# Tworzymy listę pól tekstowych wymagających kodowania.
KATEGORIE = ["marka", "paliwo"]
# Ustalamy liczbę drzew w modelu Random Forest.
LICZBA_DRZEW = 150

# Definiujemy funkcję wczytującą i sprawdzającą dane treningowe.
def wczytaj_dane():
    # Sprawdzamy, czy plik z danymi istnieje.
    if not PLIK_DANYCH.exists():
        # Zgłaszamy czytelny błąd, jeśli nie ma pliku CSV.
        raise ValueError("Brak pliku samochody.csv. Dodaj dane według szablonu.")
    # Odczytujemy plik CSV do tabeli, używając średnika jako separatora.
    dane = pd.read_csv(PLIK_DANYCH, sep=",", encoding="utf-8-sig")
    # Sprawdzamy, czy plik zawiera wszystkie potrzebne kolumny.
    if not set(KOLUMNY).issubset(dane.columns):
        # Informujemy o wymaganej strukturze pliku.
        raise ValueError("CSV musi zawierać kolumny: " + ";".join(KOLUMNY))
    # Zostawiamy tylko kolumny potrzebne do nauki modelu.
    dane = dane[KOLUMNY].copy()
    # Usuwamy wiersze z brakującymi wartościami.
    dane = dane.dropna()
    # Usuwamy zbędne spacje z nazw marek.
    dane["marka"] = dane["marka"].astype(str).str.strip()
    # Usuwamy zbędne spacje z nazw rodzajów paliwa.
    dane["paliwo"] = dane["paliwo"].astype(str).str.strip()
    # Zamieniamy wartości liczbowe na liczby lub brak danych przy błędzie.
    for kolumna in ["rok", "przebieg", "moc", "cena"]:
        # Przekształcamy pojedynczą kolumnę na wartości liczbowe.
        dane[kolumna] = pd.to_numeric(dane[kolumna], errors="coerce")
    # Usuwamy rekordy z nieprawidłowymi liczbami.
    dane = dane.dropna()
    # Zostawiamy tylko rekordy o sensownych parametrach.
    dane = dane[(dane["rok"].between(1980, 2026)) & (dane["przebieg"].between(0, 1000000)) & (dane["moc"].between(30, 1000)) & (dane["cena"] > 0) & (dane["marka"] != "") & (dane["paliwo"] != "")]
    # Sprawdzamy, czy pozostało co najmniej 20 samochodów.
    if len(dane) < 10:
        # Wyjaśniamy, że mały zbiór nie wystarcza do demonstracyjnego podziału.
        raise ValueError("Potrzeba co najmniej 10 poprawnych rekordów w CSV.")
    # Zwracamy przygotowane dane.
    return dane

# Definiujemy funkcję budującą i testującą model AI.
def trenuj_model(dane):
    # Wybieramy kolumny opisujące samochód.
    x = dane[CECHY]
    # Wybieramy ceny jako wartości, których model ma się nauczyć.
    y = dane["cena"]
    # Dzielimy dane: 80 procent na trening, 20 procent na test.
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    # Tworzymy kodowanie kategorii, tolerujące nowe wartości.
    kodowanie = ColumnTransformer([("tekst", OneHotEncoder(handle_unknown="ignore"), KATEGORIE)], remainder="passthrough")
    # Tworzymy model ze stałym ziarnem losowości.
    las = RandomForestRegressor(n_estimators=LICZBA_DRZEW, random_state=42, min_samples_leaf=2)
    # Łączymy kodowanie danych z modelem w jeden proces.
    model = Pipeline([("kodowanie", kodowanie), ("model", las)])
    # Uczymy model na części treningowej danych.
    model.fit(x_train, y_train)
    # Obliczamy prognozy dla samochodów niewidzianych w treningu.
    prognozy = model.predict(x_test)
    # Obliczamy średni bezwzględny błąd prognoz w złotówkach.
    blad = mean_absolute_error(y_test, prognozy)
    # Zwracamy model i informację o jego jakości.
    return model, blad

# Definiujemy klasę odpowiedzialną za całe okno programu.
class AutoPriceAI:
    # Definiujemy konstruktor uruchamiany przy tworzeniu aplikacji.
    def __init__(self, okno):
        # Zapamiętujemy główne okno programu.
        self.okno = okno
        # Ustawiamy tytuł okna.
        self.okno.title("AutoPrice AI - wycena samochodów")
        # Ustawiamy minimalny rozmiar okna.
        self.okno.minsize(520, 480)
        # Tworzymy miejsce na model przed jego wytrenowaniem.
        self.model = None
        # Tworzymy miejsce na wczytane dane.
        self.dane = None
        # Tworzymy główny kontener z marginesami.
        ramka = ttk.Frame(okno, padding=20)
        # Rozciągamy kontener w oknie.
        ramka.pack(fill="both", expand=True)
        # Wyświetlamy nagłówek aplikacji.
        ttk.Label(ramka, text="AutoPrice AI", font=("Arial", 20, "bold")).pack(pady=(0, 8))
        # Wyświetlamy opis programu.
        ttk.Label(ramka, text="Przewidywanie ceny auta na podstawie danych CSV").pack(pady=(0, 15))
        # Tworzymy zmienną przechowującą wybraną markę.
        self.marka = tk.StringVar()
        # Tworzymy zmienną przechowującą rok produkcji.
        self.rok = tk.StringVar(value="2018")
        # Tworzymy zmienną przechowującą przebieg.
        self.przebieg = tk.StringVar(value="150000")
        # Tworzymy zmienną przechowującą moc silnika.
        self.moc = tk.StringVar(value="150")
        # Tworzymy zmienną przechowującą rodzaj paliwa.
        self.paliwo = tk.StringVar()
        # Dodajemy etykietę wyboru marki.
        ttk.Label(ramka, text="Marka samochodu:").pack(anchor="w")
        # Tworzymy listę rozwijaną marek samochodów.
        self.lista_marek = ttk.Combobox(ramka, textvariable=self.marka, state="readonly")
        # Umieszczamy listę marek w oknie.
        self.lista_marek.pack(fill="x", pady=(0, 8))
        # Dodajemy etykietę roku produkcji.
        ttk.Label(ramka, text="Rok produkcji:").pack(anchor="w")
        # Tworzymy pole do wpisania roku produkcji.
        ttk.Entry(ramka, textvariable=self.rok).pack(fill="x", pady=(0, 8))
        # Dodajemy etykietę przebiegu.
        ttk.Label(ramka, text="Przebieg (km):").pack(anchor="w")
        # Tworzymy pole do wpisania przebiegu.
        ttk.Entry(ramka, textvariable=self.przebieg).pack(fill="x", pady=(0, 8))
        # Dodajemy etykietę mocy silnika.
        ttk.Label(ramka, text="Moc silnika (KM):").pack(anchor="w")
        # Tworzymy pole do wpisania mocy silnika.
        ttk.Entry(ramka, textvariable=self.moc).pack(fill="x", pady=(0, 8))
        # Dodajemy etykietę rodzaju paliwa.
        ttk.Label(ramka, text="Rodzaj paliwa:").pack(anchor="w")
        # Tworzymy listę rozwijaną rodzajów paliwa.
        self.lista_paliw = ttk.Combobox(ramka, textvariable=self.paliwo, state="readonly")
        # Umieszczamy listę paliw w oknie.
        self.lista_paliw.pack(fill="x", pady=(0, 12))
        # Tworzymy przycisk do uruchomienia prognozy.
        self.przycisk = ttk.Button(ramka, text="Przewiduj cenę", command=self.przewiduj, state="disabled")
        # Umieszczamy przycisk w oknie.
        self.przycisk.pack(fill="x", pady=6)
        # Tworzymy etykietę, w której pokażemy wynik.
        self.wynik = ttk.Label(ramka, text="Wczytywanie modelu...", font=("Arial", 12, "bold"), wraplength=460)
        # Umieszczamy etykietę wyniku w oknie.
        self.wynik.pack(pady=10)
        # Uruchamiamy przygotowanie modelu po zbudowaniu okna.
        self.okno.after(100, self.uruchom_model)

    # Definiujemy metodę wczytującą dane i trenującą AI.
    def uruchom_model(self):
        # Rozpoczynamy obsługę możliwych błędów pliku lub trenowania.
        try:
            # Odczytujemy i sprawdzamy dane samochodów.
            self.dane = wczytaj_dane()
            # Trenujemy model i obliczamy błąd na zbiorze testowym.
            self.model, blad = trenuj_model(self.dane)
            # Pobieramy unikalne marki występujące w danych.
            marki = sorted(self.dane["marka"].unique().tolist())
            # Pobieramy unikalne rodzaje paliwa występujące w danych.
            paliwa = sorted(self.dane["paliwo"].unique().tolist())
            # Wypełniamy listę marek wartościami z pliku.
            self.lista_marek["values"] = marki
            # Wypełniamy listę paliw wartościami z pliku.
            self.lista_paliw["values"] = paliwa
            # Wybieramy pierwszą dostępną markę.
            self.marka.set(marki[0])
            # Wybieramy pierwszy dostępny rodzaj paliwa.
            self.paliwo.set(paliwa[0])
            # Włączamy przycisk prognozy po poprawnym treningu.
            self.przycisk.config(state="normal")
            # Pokazujemy liczbę rekordów i średni błąd testowy.
            self.wynik.config(text=f"Model gotowy. Rekordy: {len(self.dane)}. Błąd MAE: {blad:,.0f} zł")
        # Przechwytujemy błędy wczytywania danych i trenowania.
        except Exception as blad:
            # Wyświetlamy przyczynę problemu w oknie.
            messagebox.showerror("Błąd uruchamiania", str(blad))
            # Informujemy, że model nie został uruchomiony.
            self.wynik.config(text="Nie udało się uruchomić modelu. Sprawdź plik CSV.")

    # Definiujemy metodę wykonującą wycenę wybranego auta.
    def przewiduj(self):
        # Rozpoczynamy obsługę błędów danych w formularzu.
        try:
            # Zamieniamy wpisany rok na liczbę całkowitą.
            rok = int(self.rok.get())
            # Zamieniamy wpisany przebieg na liczbę całkowitą.
            przebieg = int(self.przebieg.get())
            # Zamieniamy wpisaną moc na liczbę całkowitą.
            moc = int(self.moc.get())
            # Sprawdzamy, czy rok mieści się w dozwolonym zakresie.
            if not 1980 <= rok <= 2026:
                # Zgłaszamy błąd dla nieprawidłowego roku.
                raise ValueError("Rok musi być między 1980 a 2026.")
            # Sprawdzamy, czy przebieg mieści się w dozwolonym zakresie.
            if not 0 <= przebieg <= 1000000:
                # Zgłaszamy błąd dla nieprawidłowego przebiegu.
                raise ValueError("Przebieg musi być między 0 a 1 000 000 km.")
            # Sprawdzamy, czy moc silnika mieści się w dozwolonym zakresie.
            if not 30 <= moc <= 1000:
                # Zgłaszamy błąd dla nieprawidłowej mocy.
                raise ValueError("Moc musi być między 30 a 1000 KM.")
            # Budujemy tabelę zawierającą jeden samochód do wyceny.
            samochod = pd.DataFrame([{"marka": self.marka.get(), "rok": rok, "przebieg": przebieg, "moc": moc, "paliwo": self.paliwo.get()}])
            # Przekazujemy dane samochodu do wytrenowanego modelu.
            cena = float(self.model.predict(samochod)[0])
            # Pokazujemy użytkownikowi przewidywaną cenę w złotówkach.
            self.wynik.config(text=f"Przewidywana cena: {cena:,.0f} zł\nTo szacunek modelu, nie gwarantowana cena rynkowa.")
        # Przechwytujemy błędy wpisanych danych lub prognozy.
        except (ValueError, TypeError) as blad:
            # Pokazujemy komunikat z wyjaśnieniem błędu.
            messagebox.showerror("Nieprawidłowe dane", str(blad))

# Sprawdzamy, czy plik uruchomiono bezpośrednio.
if __name__ == "__main__":
    # Tworzymy główne okno graficzne Tkinter.
    okno = tk.Tk()
    # Tworzymy aplikację i przekazujemy jej okno.
    aplikacja = AutoPriceAI(okno)
    # Uruchamiamy pętlę obsługi kliknięć i zdarzeń.
    okno.mainloop()

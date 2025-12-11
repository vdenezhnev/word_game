#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Игра "Угадай слово" на основе эмбеддингов Word2Vec
"""

import os
import random
import numpy as np
from typing import List, Tuple, Dict, Optional
import json
import sys
import logging
import pickle
import hashlib

# Пробуем импортировать readline для лучшей обработки ввода
try:
    import readline
    READLINE_AVAILABLE = True
except ImportError:
    READLINE_AVAILABLE = False

# Импорт gensim для Word2Vec
try:
    from gensim.models import KeyedVectors
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False
    print("Ошибка: библиотека gensim не установлена.")
    print("Установите её командой: pip install gensim")
    sys.exit(1)

try:
    import pymorphy2
except ImportError:
    print("Ошибка: библиотека pymorphy2 не установлена.")
    print("Установите её командой: pip install pymorphy2")
    sys.exit(1)


class WordGame:
    """Класс для игры в угадывание слова по эмбеддингам"""
    
    def __init__(self, dictionary_path: str = "dictionary"):
        """
        Инициализация игры
        
        Args:
            dictionary_path: путь к папке со словарём
        """
        self.dictionary_path = dictionary_path
        self.model = None
        self.morph = pymorphy2.MorphAnalyzer()
        self.vocab = []
        self.nouns = []
        self.embeddings = {}
        self.target_word = None
        self.ranked_words = []
        self.best_position = float('inf')
        self.last_hint_position = float('inf')
        self.cache_dir = "cache"
        # Создаем директорию для кэша, если её нет
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
        
        # Файл для кэша списка существительных
        self.nouns_cache_file = os.path.join(self.cache_dir, "nouns_list.pkl")
        
    def load_model(self):
        """Загрузка Word2Vec модели"""
        if not GENSIM_AVAILABLE:
            raise ImportError("Библиотека gensim не установлена. Установите: pip install gensim")
        
        print("Загрузка Word2Vec модели...")
        
        # Пробуем загрузить бинарный формат (быстрее)
        model_bin = os.path.join(self.dictionary_path, 'model.bin')
        model_txt = os.path.join(self.dictionary_path, 'model.txt')
        
        try:
            if os.path.exists(model_bin):
                print("Загрузка из бинарного файла...")
                self.model = KeyedVectors.load_word2vec_format(model_bin, binary=True, unicode_errors='ignore')
            elif os.path.exists(model_txt):
                print("Загрузка из текстового файла...")
                self.model = KeyedVectors.load_word2vec_format(model_txt, binary=False, unicode_errors='ignore')
            else:
                raise FileNotFoundError(
                    f"Не найден файл модели Word2Vec в {self.dictionary_path}\n"
                    f"Ожидаются файлы: model.bin или model.txt"
                )
            
            print(f"Модель загружена успешно! Размерность: {self.model.vector_size}, Слов в словаре: {len(self.model)}")
        except Exception as e:
            print(f"Ошибка при загрузке Word2Vec модели: {e}")
            raise
    
    def load_vocabulary(self) -> List[str]:
        """Загрузка словаря из модели Word2Vec"""
        if self.model is None:
            raise ValueError("Модель не загружена. Сначала вызовите load_model()")
        # Словарь берется из модели
        vocab = list(self.model.key_to_index.keys())
        
        if len(vocab) == 0:
            raise ValueError("Словарь модели пуст. Проверьте файлы модели.")
        
        print(f"Загружено {len(vocab)} слов из модели")
        return vocab
    
    def extract_word_from_tagged(self, tagged_word: str) -> str:
        """
        Извлекает слово из формата 'слово_POS' (например, 'год_NOUN' -> 'год')
        
        Args:
            tagged_word: слово с тегом части речи
            
        Returns:
            извлеченное слово
        """
        # Если есть подчеркивание, берем часть до последнего подчеркивания
        if '_' in tagged_word:
            # Разделяем по последнему подчеркиванию
            parts = tagged_word.rsplit('_', 1)
            if len(parts) == 2:
                return parts[0]
        return tagged_word
    
    def is_noun_nominative(self, word: str) -> bool:
        """
        Проверка, является ли слово существительным в именительном падеже
        
        Args:
            word: слово для проверки (может быть в формате 'слово_POS')
            
        Returns:
            True если слово - существительное в именительном падеже
        """
        # Проверяем, есть ли тег части речи в формате 'слово_POS'
        if '_NOUN' in word:
            # Извлекаем само слово
            base_word = self.extract_word_from_tagged(word)
            # Проверяем, что извлеченное слово является существительным в именительном падеже
            try:
                parsed = self.morph.parse(base_word)[0]
                # Проверяем, что это существительное (NOUN)
                if 'NOUN' not in parsed.tag:
                    return False
                # Проверяем, что это именительный падеж (nomn)
                if 'nomn' not in parsed.tag:
                    return False
                return True
            except Exception:
                # Если не удалось распарсить, но есть тег _NOUN, считаем что это существительное
                # и проверяем только что это не другие части речи
                return True
        else:
            # Если нет тега, проверяем обычным способом
            try:
                parsed = self.morph.parse(word)[0]
                # Проверяем, что это существительное (NOUN)
                if 'NOUN' not in parsed.tag:
                    return False
                # Проверяем, что это именительный падеж (nomn)
                if 'nomn' not in parsed.tag:
                    return False
                return True
            except Exception:
                return False
    
    def filter_nouns(self, vocab: List[str]) -> List[str]:
        """
        Фильтрация словаря для получения только существительных в именительном падеже
        
        Args:
            vocab: список всех слов (могут быть в формате 'слово_POS')
            
        Returns:
            список существительных в именительном падеже (в формате без тегов)
        """
        print("Фильтрация словаря для существительных в именительном падеже...")
        nouns = []
        nouns_set = set()  # Для исключения дубликатов
        
        for tagged_word in vocab:
            # Пропускаем слова, которые явно не существительные
            if '_NOUN' not in tagged_word:
                continue
            
            # Извлекаем слово из формата 'слово_POS'
            base_word = self.extract_word_from_tagged(tagged_word)
            
            # Проверяем, что это существительное в именительном падеже
            if self.is_noun_nominative(tagged_word):
                # Используем извлеченное слово без тега
                if base_word not in nouns_set:
                    nouns.append(base_word)
                    nouns_set.add(base_word)
        
        if len(nouns) == 0:
            print("\n" + "=" * 70)
            print("ОШИБКА: Не найдено ни одного существительного в именительном падеже!")
            print("=" * 70)
            print(f"\nВсего слов в словаре: {len(vocab)}")
            
            # Подсчитываем слова с тегом _NOUN
            noun_tagged = [w for w in vocab if '_NOUN' in w]
            print(f"Слов с тегом _NOUN: {len(noun_tagged)}")
            
            if len(vocab) > 0:
                print("\nПримеры слов из словаря (первые 20):")
                for word in vocab[:20]:
                    base = self.extract_word_from_tagged(word)
                    try:
                        parsed = self.morph.parse(base)[0]
                        is_noun = 'NOUN' in parsed.tag
                        is_nomn = 'nomn' in parsed.tag
                        status = "✓" if (is_noun and is_nomn) else "✗"
                        print(f"  {status} '{word}' -> '{base}' - {parsed.tag}")
                    except:
                        print(f"  ? '{word}' -> '{base}' - не удалось распарсить")
            
            print("\n" + "=" * 70)
            print("ВОЗМОЖНЫЕ ПРИЧИНЫ:")
            print("=" * 70)
            print("1. Модель содержит слова в других падежах (не именительном)")
            print("2. Модель содержит лемматизированные формы")
            print("3. Словарь модели не содержит русских существительных")
            print("\nРЕШЕНИЕ:")
            print("Используйте модель, которая содержит существительные в именительном падеже")
            print("или измените фильтрацию в коде.")
            print("=" * 70)
            raise ValueError("Не найдено существительных в именительном падеже. Проверьте словарь модели.")
        
        print(f"Найдено {len(nouns)} существительных в именительном падеже")
        return nouns
    
    def find_word_in_model(self, word: str) -> Optional[str]:
        """
        Ищет слово в модели, учитывая формат 'слово_POS'
        
        Args:
            word: слово для поиска
            
        Returns:
            ключ слова в модели или None
        """
        # Сначала пробуем найти слово как есть
        if word in self.model:
            return word
        
        # Пробуем найти с тегом _NOUN
        word_with_tag = f"{word}_NOUN"
        if word_with_tag in self.model:
            return word_with_tag
        
        # Пробуем найти все варианты с разными тегами
        for key in self.model.key_to_index.keys():
            base = self.extract_word_from_tagged(key)
            if base == word:
                return key
        
        return None
    
    def get_embedding(self, word: str) -> np.ndarray:
        """
        Получение эмбеддинга слова из Word2Vec модели
        
        Args:
            word: слово (может быть без тега, но в модели хранится с тегом)
            
        Returns:
            вектор эмбеддинга
        """
        if word in self.embeddings:
            return self.embeddings[word]
        
        try:
            # Ищем слово в модели (с учетом формата 'слово_POS')
            model_key = self.find_word_in_model(word)
            if model_key is not None:
                embedding = self.model[model_key]
                self.embeddings[word] = embedding
                return embedding
            else:
                # Если слова нет в словаре, возвращаем нулевой вектор
                embedding = np.zeros(self.model.vector_size)
                self.embeddings[word] = embedding
                return embedding
        except Exception as e:
            print(f"Ошибка при получении эмбеддинга для слова '{word}': {e}")
            embedding = np.zeros(self.model.vector_size)
            self.embeddings[word] = embedding
            return embedding
    
    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Вычисление косинусной близости между двумя векторами
        
        Args:
            vec1: первый вектор
            vec2: второй вектор
            
        Returns:
            косинусная близость (от -1 до 1)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 * norm2)
    
    def get_embeddings_batch(self, words: List[str]) -> Dict[str, np.ndarray]:
        """
        Получение эмбеддингов для списка слов из Word2Vec модели
        
        Args:
            words: список слов (без тегов)
            
        Returns:
            словарь {слово: эмбеддинг}
        """
        embeddings_dict = {}
        
        # Для Word2Vec получаем все эмбеддинги сразу (очень быстро)
        print(f"Получение эмбеддингов для {len(words)} слов из Word2Vec...")
        for word in words:
            # Ищем слово в модели (с учетом формата 'слово_POS')
            model_key = self.find_word_in_model(word)
            if model_key is not None:
                embeddings_dict[word] = self.model[model_key]
                self.embeddings[word] = self.model[model_key]
            else:
                embeddings_dict[word] = np.zeros(self.model.vector_size)
                self.embeddings[word] = np.zeros(self.model.vector_size)
        print("Эмбеддинги получены!")
        
        return embeddings_dict
    
    def save_nouns_cache(self, nouns: List[str], vocab_hash: str):
        """
        Сохраняет список существительных в кэш
        
        Args:
            nouns: список существительных
            vocab_hash: хэш словаря модели (для проверки актуальности)
        """
        try:
            cache_data = {
                'nouns': nouns,
                'vocab_hash': vocab_hash,
                'dictionary_path': self.dictionary_path
            }
            with open(self.nouns_cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
        except Exception as e:
            print(f"Ошибка при сохранении кэша существительных: {e}")
    
    def load_nouns_cache(self) -> Optional[List[str]]:
        """
        Загружает список существительных из кэша
        
        Returns:
            список существительных или None, если кэш не найден или устарел
        """
        if not os.path.exists(self.nouns_cache_file):
            return None
        
        try:
            with open(self.nouns_cache_file, 'rb') as f:
                cached_data = pickle.load(f)
            
            # Проверяем, что кэш актуален (путь к словарю совпадает)
            if cached_data.get('dictionary_path') != self.dictionary_path:
                return None
            
            # Проверяем хэш словаря (если модель изменилась, кэш недействителен)
            # Для этого нужно загрузить модель и проверить хэш
            # Пока просто проверяем наличие файла модели
            if self.model is None:
                # Если модель не загружена, загружаем для проверки
                self.load_model()
            
            # Вычисляем хэш текущего словаря
            current_vocab = list(self.model.key_to_index.keys())
            vocab_str = ','.join(sorted(current_vocab))
            current_vocab_hash = hashlib.md5(vocab_str.encode('utf-8')).hexdigest()[:16]
            
            # Если хэш совпадает, используем кэш
            if cached_data.get('vocab_hash') == current_vocab_hash:
                print(f"Загружен кэш существительных: {len(cached_data.get('nouns', []))} слов")
                return cached_data.get('nouns')
            else:
                print("Кэш существительных устарел (словарь модели изменился)")
                return None
        except Exception as e:
            print(f"Ошибка при загрузке кэша существительных: {e}")
            return None
    
    def get_cache_filename(self, target_word: str, nouns_hash: str) -> str:
        """
        Генерирует имя файла кэша для ранжированного списка
        
        Args:
            target_word: целевое слово
            nouns_hash: хэш списка существительных (для проверки актуальности)
            
        Returns:
            путь к файлу кэша
        """
        # Создаем хэш из целевого слова и хэша списка существительных
        cache_key = f"{target_word}_{nouns_hash}"
        cache_hash = hashlib.md5(cache_key.encode('utf-8')).hexdigest()
        return os.path.join(self.cache_dir, f"ranking_{cache_hash}.pkl")
    
    def load_ranking_cache(self, target_word: str, nouns_hash: str) -> Optional[List[Tuple[str, float]]]:
        """
        Загружает ранжированный список из кэша
        
        Args:
            target_word: целевое слово
            nouns_hash: хэш списка существительных
            
        Returns:
            ранжированный список или None, если кэш не найден
        """
        cache_file = self.get_cache_filename(target_word, nouns_hash)
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    cached_data = pickle.load(f)
                    # Проверяем, что кэш актуален
                    if cached_data.get('nouns_hash') == nouns_hash and cached_data.get('target_word') == target_word:
                        print(f"Загружен кэш ранжирования для слова '{target_word}'")
                        return cached_data.get('ranked_words')
            except Exception as e:
                print(f"Ошибка при загрузке кэша: {e}")
        return None
    
    def save_ranking_cache(self, target_word: str, nouns_hash: str, ranked_words: List[Tuple[str, float]]):
        """
        Сохраняет ранжированный список в кэш
        
        Args:
            target_word: целевое слово
            nouns_hash: хэш списка существительных
            ranked_words: ранжированный список
        """
        cache_file = self.get_cache_filename(target_word, nouns_hash)
        try:
            cache_data = {
                'target_word': target_word,
                'nouns_hash': nouns_hash,
                'ranked_words': ranked_words
            }
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
        except Exception as e:
            print(f"Ошибка при сохранении кэша: {e}")
    
    def get_nouns_hash(self) -> str:
        """
        Вычисляет хэш списка существительных для проверки актуальности кэша
        
        Returns:
            хэш списка существительных
        """
        nouns_str = ','.join(sorted(self.nouns))
        return hashlib.md5(nouns_str.encode('utf-8')).hexdigest()[:16]
    
    def rank_words(self, target_word: str, candidate_words: List[str]) -> List[Tuple[str, float]]:
        """
        Ранжирование слов по близости к целевому слову
        
        Args:
            target_word: целевое слово
            candidate_words: список слов-кандидатов
            
        Returns:
            список кортежей (слово, близость), отсортированный по убыванию близости
        """
        # Проверяем кэш
        nouns_hash = self.get_nouns_hash()
        cached_ranking = self.load_ranking_cache(target_word, nouns_hash)
        if cached_ranking is not None:
            return cached_ranking
        
        print(f"Ранжирование слов относительно '{target_word}'...")
        print("Это может занять некоторое время (выполняется только один раз для каждого слова)...")
        
        # Получаем эмбеддинг целевого слова
        target_embedding = self.get_embedding(target_word)
        
        # Фильтруем слова (исключаем целевое)
        words_to_process = [w for w in candidate_words if w != target_word]
        
        print(f"Получение эмбеддингов для {len(words_to_process)} слов...")
        # Получаем эмбеддинги
        word_embeddings = self.get_embeddings_batch(words_to_process)
        
        print("Вычисление косинусной близости...")
        similarities = []
        for word in words_to_process:
            if word in word_embeddings:
                word_embedding = word_embeddings[word]
                similarity = self.cosine_similarity(target_embedding, word_embedding)
                similarities.append((word, similarity))
        
        print("Сортировка результатов...")
        # Сортируем по убыванию близости
        similarities.sort(key=lambda x: x[1], reverse=True)
        print("Ранжирование завершено!")
        
        # Сохраняем в кэш
        self.save_ranking_cache(target_word, nouns_hash, similarities)
        print(f"Результаты сохранены в кэш для быстрого доступа в будущем")
        
        return similarities
    
    def start_game(self):
        """Начало новой игры"""
        # Загружаем модель, если ещё не загружена
        if self.model is None:
            self.load_model()
        
        # Загружаем и фильтруем словарь
        if not self.nouns:
            # Пробуем загрузить из кэша
            cached_nouns = self.load_nouns_cache()
            if cached_nouns is not None:
                self.nouns = cached_nouns
            else:
                # Если кэша нет, загружаем и фильтруем
                vocab = self.load_vocabulary()
                self.nouns = self.filter_nouns(vocab)
                # Сохраняем в кэш
                vocab_str = ','.join(sorted(vocab))
                vocab_hash = hashlib.md5(vocab_str.encode('utf-8')).hexdigest()[:16]
                self.save_nouns_cache(self.nouns, vocab_hash)
        
        # Выбираем случайное слово
        self.target_word = random.choice(self.nouns)
        print(f"\n{'='*50}")
        print("Игра началась! Я задумал слово.")
        print("Введите слово-кандидат, 'HELP' для подсказки или 'STOP' для завершения.")
        print(f"{'='*50}\n")
        
        # Ранжируем все остальные слова
        self.ranked_words = self.rank_words(self.target_word, self.nouns)
        # Создаём словарь для быстрого поиска позиции
        self.word_to_position = {word: idx + 1 for idx, (word, _) in enumerate(self.ranked_words)}
        
        self.best_position = float('inf')
        self.last_hint_position = float('inf')
    
    def get_word_position(self, word: str) -> Optional[int]:
        """
        Получение позиции слова в ранжированном списке
        
        Args:
            word: слово
            
        Returns:
            позиция в списке (начиная с 1) или None если слово не найдено
        """
        return self.word_to_position.get(word)
    
    def get_hint(self) -> Optional[str]:
        """
        Получение подсказки (слово на одну позицию выше лучшей попытки)
        
        Returns:
            слово-подсказка или None
        """
        # Используем лучшую позицию из попыток или последней подсказки
        if self.best_position == float('inf') and self.last_hint_position == float('inf'):
            # Если ещё не было попыток, даём слово на позиции 1
            hint_position = 1
        else:
            # Берём минимум из лучшей попытки и последней подсказки
            current_best = min(self.best_position, self.last_hint_position)
            hint_position = max(1, current_best - 1)
        
        if hint_position > len(self.ranked_words):
            return None
        
        hint_word, _ = self.ranked_words[hint_position - 1]
        self.last_hint_position = hint_position
        return hint_word
    
    def clean_input(self, text: str) -> str:
        """
        Очищает ввод от невидимых символов (backspace, delete и т.д.)
        и исправляет проблемы с редактированием в терминале
        
        Args:
            text: исходный текст
            
        Returns:
            очищенный текст
        """
        if not text:
            return ""
        
        import re
        # Удаляем все управляющие символы (backspace \x08, delete \x7f и т.д.)
        # Это включает: \x00-\x08 (NULL-BS), \x0B-\x0C (VT-FF), \x0E-\x1F (SO-US), \x7F (DEL)
        cleaned = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F\x7F]', '', text)
        
        # Оставляем только печатаемые символы (буквы, цифры, знаки препинания) и пробелы
        # Используем isprintable() который возвращает True для всех печатаемых символов
        cleaned = ''.join(char for char in cleaned if char.isprintable() or char.isspace())
        
        # Удаляем пробелы в начале и конце
        cleaned = cleaned.strip()
        
        return cleaned
    
    def safe_input(self, prompt: str) -> str:
        """
        Безопасный ввод с правильной обработкой редактирования
        
        Args:
            prompt: приглашение для ввода
            
        Returns:
            очищенная строка ввода
        """
        try:
            # Если readline доступен, он автоматически обрабатывает редактирование правильно
            user_input = input(prompt)
            # Очищаем от возможных артефактов
            cleaned = self.clean_input(user_input)
            return cleaned
        except (EOFError, KeyboardInterrupt):
            # Обрабатываем Ctrl+C и Ctrl+D
            raise
        except Exception as e:
            # В случае любой ошибки, пробуем обычный input
            user_input = input(prompt)
            return self.clean_input(user_input)
    
    def play(self):
        """Основной игровой цикл"""
        self.start_game()
        
        while True:
            # Используем безопасный ввод с правильной обработкой редактирования
            user_input = self.safe_input("Ваше слово: ")
            
            if not user_input:
                continue
            
            user_input_lower = user_input.lower()
            
            # Команда STOP
            if user_input_lower == "stop":
                print(f"\nПравильный ответ: {self.target_word}")
                print("Игра завершена.")
                break
            
            # Команда HELP
            if user_input_lower == "help":
                hint = self.get_hint()
                if hint:
                    print(f"Подсказка: попробуйте слово '{hint}'")
                else:
                    print("Подсказка недоступна.")
                continue
            
            # Проверка слова
            word = user_input_lower
            
            # Проверяем, есть ли слово в словаре
            if word not in self.nouns:
                print(f"Слово '{word}' не найдено в словаре существительных.")
                continue
            
            # Проверяем, угадал ли пользователь
            if word == self.target_word:
                print(f"\n🎉 Поздравляю! Вы угадали слово '{self.target_word}'!")
                break
            
            # Получаем позицию слова в ранжированном списке
            position = self.get_word_position(word)
            
            if position is None:
                # Это может быть, если слово совпадает с целевым (но мы уже проверили это выше)
                # или если слово не было включено в ранжирование по какой-то причине
                print("Ошибка: не удалось определить позицию слова в ранжированном списке.")
                continue
            
            print(f"Слово '{word}' находится на позиции {position} в ранжированном списке.")
            
            # Обновляем лучшую позицию
            if position < self.best_position:
                self.best_position = position


def main():
    """Главная функция"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Игра "Угадай слово" на основе эмбеддингов')
    parser.add_argument('--dictionary', type=str, default='dictionary',
                       help='Путь к папке с моделью (по умолчанию: dictionary)')
    args = parser.parse_args()
    
    game = WordGame(dictionary_path=args.dictionary)
    try:
        game.play()
    except KeyboardInterrupt:
        print("\n\nИгра прервана пользователем.")
    except Exception as e:
        print(f"\nОшибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

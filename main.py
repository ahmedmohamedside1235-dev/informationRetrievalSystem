# main.py - the Tkinter window and the control of the whole program.

# Import the os module to work with folders and files.
import os
# Import the sys module to find the Python program that runs this file.
import sys
# Import Tkinter and give it the short name tk.
import tkinter as tk
# Import the dialog that lets the user choose a folder.
from tkinter import filedialog
# Import the message boxes used for errors and warnings.
from tkinter import messagebox
# Import ttk, which contains the modern-looking widgets and the Treeview table.
from tkinter import ttk
# Import the font tools, used to measure the width of the document labels.
from tkinter import font as tkfont
# Import SparkSession, which is used to start Spark.
from pyspark.sql import SparkSession
# Import the build function of the Positional Index file.
from positional_index import build_positional_index
# Import the Boolean search function of the Positional Index file.
from positional_index import search_positional_boolean
# Import the build function of the Inverted Index file.
from inverted_index import build_inverted_index
# Import the Boolean search function of the Inverted Index file.
from inverted_index import search_inverted_boolean
# Import the build function of the Term-Document Matrix file.
from term_matrix import build_term_matrix
# Import the Boolean search function of the Term-Document Matrix file.
from term_matrix import search_term_matrix_boolean
# Import the ranking functions (TF-IDF weights and cosine similarity).
from ranking import build_ranking_data
from ranking import get_scoring_words
from ranking import calculate_ranking
from ranking import build_collection_tables


# ---------------------------------------------------------------
# Constants: model names, fonts, and colors.
# ---------------------------------------------------------------

# The name of the first model.
POSITIONAL_MODEL = "Positional Index"
# The name of the second model.
INVERTED_MODEL = "Inverted Index"
# The name of the third model.
MATRIX_MODEL = "Term-Document Matrix"

# The font used for normal text.
FONT_NAME = "Segoe UI"
# The font used to show the text of a document.
TEXT_FONT_NAME = "Consolas"

# The color of the window background.
BACKGROUND_COLOR = "#F3F4F6"
# The color of the dark bar at the top of each screen.
HEADER_COLOR = "#1F3A5F"
# The color of the main text inside the dark bar.
HEADER_TEXT_COLOR = "#FFFFFF"
# The color of the small text inside the dark bar.
HEADER_SUBTEXT_COLOR = "#C9D6EA"
# The color of the main buttons and of the selected rows.
ACCENT_COLOR = "#2563EB"
# The color of a main button when the mouse is over it.
ACCENT_DARK_COLOR = "#1D4ED8"
# The color of the white areas (tables and document text).
CARD_COLOR = "#FFFFFF"
# The color of the normal text.
TEXT_COLOR = "#111827"
# The color of the small gray help text.
GRAY_TEXT_COLOR = "#6B7280"
# The color of the thin lines around the areas.
LINE_COLOR = "#D1D5DB"
# The color of every second row in the results table.
STRIPE_COLOR = "#F3F6FB"

# Create a dictionary with the colors of the status messages.
MESSAGE_COLORS = {}
# Normal messages are dark gray.
MESSAGE_COLORS["info"] = "#374151"
# Good messages are green.
MESSAGE_COLORS["success"] = "#15803D"
# Problem messages are red.
MESSAGE_COLORS["error"] = "#B91C1C"

# The names of the table columns that contain text (they are aligned to the left).
TEXT_COLUMNS = ["Term", "Document ID", "Positions", "Documents", "Matched document", "Starting positions", "Phrase token ranges", "Phrase"]


# ---------------------------------------------------------------
# Program memory: one dictionary that remembers the important data.
# ---------------------------------------------------------------

# Create an empty dictionary to store the program data.
app_data = {}
# The Spark session starts as None because Spark is not started yet.
app_data["spark"] = None
# The imported folder path starts as an empty text.
app_data["folder_path"] = ""
# The list of documents starts empty.
app_data["documents"] = []
# The Positional Index model does not exist yet.
app_data["positional_model"] = None
# The Inverted Index model does not exist yet.
app_data["inverted_model"] = None
# The Term-Document Matrix model does not exist yet.
app_data["matrix_model"] = None
# The rows that are shown in the results table start empty.
app_data["current_rows"] = []
# The column that holds the document ID in the results table (-1 means there is none).
app_data["document_column"] = -1
# Ranking: the collection statistics, the ranking of the current query, and its details window.
app_data["ranking_data"] = None
app_data["ranking_result"] = None
app_data["ranking_window"] = None
app_data["ranking_canvas"] = None
# The window with the tables of the whole collection.
app_data["collection_window"] = None
# The window that displays the full index of the selected model, and the model it shows.
app_data["full_index_window"] = None
app_data["full_index_model"] = ""


# ---------------------------------------------------------------
# Spark and dataset functions.
# ---------------------------------------------------------------

# This function starts Spark in local mode and returns the session.
def create_spark_session():
    # Tell Spark workers to use the same Python that runs this program.
    os.environ["PYSPARK_PYTHON"] = sys.executable
    # Tell the Spark driver to use the same Python as well.
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    # Get the Spark session builder.
    builder = SparkSession.builder
    # Run Spark on this computer only (local mode, all CPU cores).
    builder = builder.master("local[*]")
    # Give the Spark application a name.
    builder = builder.appName("InformationRetrievalSystem")
    # Turn off the Spark web page because we do not need it.
    builder = builder.config("spark.ui.enabled", "false")
    # Use only 4 partitions because our data is small.
    builder = builder.config("spark.sql.shuffle.partitions", "4")
    # Create the Spark session (or reuse one that already exists).
    spark = builder.getOrCreate()
    # Show only error messages from Spark, not the long logs.
    spark.sparkContext.setLogLevel("ERROR")
    # Give the Spark session back to the caller.
    return spark


# This function creates a sort key so names like d1, d2, d10 are in natural order.
# The key has 3 parts: the text before the last number, the last number, and the full file name.
def get_natural_sort_key(file_name):
    # Remove the file extension, for example d10.txt becomes d10.
    name_without_extension = os.path.splitext(file_name)[0]
    # Convert the name to lowercase so capital letters do not change the order.
    lower_name = name_without_extension.lower()
    # Start at the end of the name.
    number_start = len(lower_name)
    # Repeat while the character before this position is a digit.
    while number_start > 0 and lower_name[number_start - 1].isdecimal():
        # Move one step to the left.
        number_start = number_start - 1
    # Get the text before the number, for example "d".
    text_part = lower_name[:number_start]
    # Get the digits at the end of the name, for example "10".
    number_text = lower_name[number_start:]
    # Check if the name ends with digits.
    if number_text != "":
        # Convert the digits to a real number, so 2 is smaller than 10.
        number_part = int(number_text)
    # Otherwise the name has no number at the end.
    else:
        # Use -1 so names without a number come before names with a number.
        number_part = -1
    # Return the three parts. The full file name is used last to keep the order fixed.
    return (text_part, number_part, file_name)


# This function reads all TXT files in a folder.
# It returns two values: the list of documents and an error message.
def read_documents(folder_path):
    # Create an empty list to store the documents.
    documents = []
    # Try to list the names inside the folder.
    try:
        # Get all file and folder names inside the folder.
        all_names = os.listdir(folder_path)
    # If something goes wrong, run the lines below.
    except Exception as error:
        # Return no documents and an error message.
        return [], "The folder could not be opened: " + str(error)
    # Check if the folder has nothing inside it.
    if len(all_names) == 0:
        # Return no documents and a message about the empty folder.
        return [], "The selected folder is empty."
    # Sort the names in natural order (d1, d2, d10) using our own sort key function.
    all_names.sort(key=get_natural_sort_key)
    # Go through every name inside the folder.
    for file_name in all_names:
        # Check if the name ends with .txt (capital letters are also accepted).
        if file_name.lower().endswith(".txt"):
            # Build the full path of the file.
            full_path = os.path.join(folder_path, file_name)
            # Make sure it is a real file and not a folder.
            if os.path.isfile(full_path):
                # Try to read the file.
                try:
                    # Open the file for reading (utf-8-sig also handles a hidden BOM mark).
                    with open(full_path, "r", encoding="utf-8-sig") as text_file:
                        # Read the whole text of the file.
                        document_text = text_file.read()
                # If the file cannot be read, run the lines below.
                except Exception as error:
                    # Return no documents and an error message with the file name.
                    return [], "Could not read the file " + file_name + ": " + str(error)
                # Use the file name without ".txt" as the Document ID.
                document_id = os.path.splitext(file_name)[0]
                # Add the Document ID and its text to the list.
                documents.append((document_id, document_text))
    # Check if no TXT file was found.
    if len(documents) == 0:
        # Return no documents and a message about the missing TXT files.
        return [], "No TXT files were found in the selected folder."
    # Return the documents and an empty error message.
    return documents, ""


# This function shows a message in a label, using a color that matches the kind of message.
# The kind can be "info", "success", or "error".
def set_status(label, text, kind):
    # Get the color that belongs to this kind of message.
    message_color = MESSAGE_COLORS[kind]
    # Show the text in the label with that color.
    label.config(text=text, foreground=message_color)


# This function runs when the user clicks the Import Dataset button.
def import_dataset_clicked():
    # Open the folder selection window and get the chosen folder.
    folder_path = filedialog.askdirectory(title="Select the dataset folder")
    # Check if the user closed the window without choosing a folder.
    if folder_path == "":
        # Stop the function.
        return
    # Check that the chosen path is really a folder.
    if not os.path.isdir(folder_path):
        # Show an error message.
        messagebox.showerror("Invalid Folder", "The selected path is not a valid folder.")
        # Stop the function.
        return
    # Tell the user that the files are being read.
    set_status(start_status_label, "Reading the TXT files...", "info")
    # Refresh the window so the message appears immediately.
    window.update()
    # Read all TXT files from the folder.
    documents, error_message = read_documents(folder_path)
    # Check if reading the folder gave an error message.
    if error_message != "":
        # Show the error message on the screen.
        set_status(start_status_label, error_message, "error")
        # Show the error message in a message box.
        messagebox.showerror("Import Error", error_message)
        # Stop the function.
        return
    # Tell the user that Spark is working now.
    set_status(start_status_label, "Starting Spark and building the models. Please wait...", "info")
    # Refresh the window so the message appears immediately.
    window.update()
    # Check if Spark is not started yet.
    if app_data["spark"] is None:
        # Try to start Spark.
        try:
            # Create the Spark session and remember it.
            app_data["spark"] = create_spark_session()
        # If Spark cannot start, run the lines below.
        except Exception as error:
            # Show a short error message on the screen.
            set_status(start_status_label, "Spark could not start.", "error")
            # Show a longer error message in a message box.
            messagebox.showerror("Spark Error", "Spark could not start. Please check that Java is installed.\n\nDetails: " + str(error))
            # Stop the function.
            return
    # Get the Spark session from the program memory.
    spark = app_data["spark"]
    # Try to build the three models.
    try:
        # Build the Positional Index with Spark.
        positional_model = build_positional_index(spark, documents)
        # Build the Inverted Index with Spark.
        inverted_model = build_inverted_index(spark, documents)
        # Build the Term-Document Matrix with Spark.
        matrix_model = build_term_matrix(spark, documents)
        # Calculate N, DF, IDF and the document vector lengths with Spark.
        ranking_data = build_ranking_data(spark, positional_model)
    # If building a model fails, run the lines below.
    except Exception as error:
        # Show a short error message on the screen.
        set_status(start_status_label, "The models could not be built.", "error")
        # Show a longer error message in a message box.
        messagebox.showerror("Model Error", "The models could not be built.\n\nDetails: " + str(error))
        # Stop the function.
        return
    # Save the folder path in the program memory.
    app_data["folder_path"] = folder_path
    # Save the documents in the program memory.
    app_data["documents"] = documents
    # Save the Positional Index in the program memory.
    app_data["positional_model"] = positional_model
    # Save the Inverted Index in the program memory.
    app_data["inverted_model"] = inverted_model
    # Save the Term-Document Matrix in the program memory.
    app_data["matrix_model"] = matrix_model
    # Save the ranking statistics and close the ranking details of the previous dataset.
    app_data["ranking_data"] = ranking_data
    clear_ranking()
    # The collection tables of the previous dataset are closed too.
    close_collection_window()
    # The full index window of the previous dataset is closed too.
    close_full_index_window()
    # Show the folder path on the first screen.
    folder_label.config(text="Dataset folder: " + folder_path)
    # Show the number of imported documents on the first screen.
    count_label.config(text="Number of imported documents: " + str(len(documents)))
    # Show a success message.
    set_status(start_status_label, "Dataset imported. All three models were built.", "success")
    # Enable the button that opens the search screen.
    open_search_button.config(state="normal")


# ---------------------------------------------------------------
# Document viewer functions.
# ---------------------------------------------------------------

# This function finds the original text of a document. It returns None if the document is not found.
def find_document_text(document_id):
    # Go through every imported document.
    for document in app_data["documents"]:
        # Check if this is the document we are looking for.
        if document[0] == document_id:
            # Return the original text of the document.
            return document[1]
    # The document was not found.
    return None


# This function opens a new window that shows the complete original text of a document.
def open_document_viewer(document_id):
    # Get the original text that was read from the file.
    document_text = find_document_text(document_id)
    # Check if the document was not found.
    if document_text is None:
        # Show an error message.
        messagebox.showerror("Document Not Found", "The document " + document_id + " could not be found.")
        # Stop the function.
        return
    # Create a new window on top of the main window.
    viewer_window = tk.Toplevel(window)
    # Set the title of the new window.
    viewer_window.title("Document: " + document_id)
    # Set the starting size of the new window.
    viewer_window.geometry("720x520")
    # Set the smallest size of the new window.
    viewer_window.minsize(400, 300)
    # Set the background color of the new window.
    viewer_window.configure(background=BACKGROUND_COLOR)
    # Count the tokens (words separated by whitespace) of the document.
    token_count = len(document_text.lower().split())
    # Create the text of the information bar.
    info_text = "Document: " + document_id + "     |     Tokens: " + str(token_count)
    # Create the dark information bar at the top.
    info_label = tk.Label(viewer_window, text=info_text, font=(FONT_NAME, 12, "bold"), bg=HEADER_COLOR, fg=HEADER_TEXT_COLOR, anchor="w", padx=15, pady=10)
    # Place the information bar at the top.
    info_label.pack(side="top", fill="x")
    # Create the Close button.
    close_button = ttk.Button(viewer_window, text="Close", command=viewer_window.destroy)
    # Place the Close button at the bottom.
    close_button.pack(side="bottom", pady=10)
    # Create the frame that holds the text and its scrollbar.
    text_frame = ttk.Frame(viewer_window, padding=10)
    # Place the frame in the free space of the window.
    text_frame.pack(side="top", fill="both", expand=True)
    # Create the text box that shows the document.
    document_box = tk.Text(text_frame, wrap="word", font=(TEXT_FONT_NAME, 11), bg=CARD_COLOR, fg=TEXT_COLOR, relief="flat", padx=12, pady=10, highlightthickness=1, highlightbackground=LINE_COLOR)
    # Create the vertical scrollbar of the text box.
    text_scrollbar = ttk.Scrollbar(text_frame, orient="vertical", command=document_box.yview)
    # Connect the scrollbar to the text box.
    document_box.configure(yscrollcommand=text_scrollbar.set)
    # Place the scrollbar on the right side.
    text_scrollbar.pack(side="right", fill="y")
    # Place the text box on the left side.
    document_box.pack(side="left", fill="both", expand=True)
    # Put the complete original text inside the text box.
    document_box.insert("1.0", document_text)
    # Make the text box read-only so the document cannot be changed.
    document_box.config(state="disabled")


# This function fills the list of documents that belong to the current search results.
def fill_document_list(document_ids):
    # Remove all old items from the list.
    document_listbox.delete(0, "end")
    # Go through every document ID.
    for document_id in document_ids:
        # Add the document ID to the end of the list.
        document_listbox.insert("end", document_id)
    # Show how many documents are in the list.
    documents_title_label.config(text="Documents in the results (" + str(len(document_ids)) + ")")
    # Check if the list has at least one document.
    if len(document_ids) > 0:
        # Enable the Open Document button.
        open_document_button.config(state="normal")
    # Otherwise the list is empty.
    else:
        # Disable the Open Document button.
        open_document_button.config(state="disabled")


# This function runs when the user clicks the Open Document button.
def open_selected_document_clicked():
    # Get the numbers of the selected items of the list.
    selected_indexes = document_listbox.curselection()
    # Check if no document is selected.
    if len(selected_indexes) == 0:
        # Ask the user to select a document first.
        messagebox.showinfo("No Document Selected", "Please select a document from the list first.")
        # Stop the function.
        return
    # Get the document ID of the first selected item.
    document_id = document_listbox.get(selected_indexes[0])
    # Open the document in a new window.
    open_document_viewer(document_id)


# This function runs when the user double-clicks a document in the list.
def document_list_double_clicked(event):
    # Open the selected document.
    open_selected_document_clicked()


# This function runs when the user double-clicks a row of the results table.
def table_double_clicked(event):
    # Find the table row under the mouse (it is empty if the mouse is not on a row).
    clicked_item = results_table.identify_row(event.y)
    # Check if the mouse was not on a row.
    if clicked_item == "":
        # Stop the function.
        return
    # Get the column that holds the document ID in the current table.
    document_column = app_data["document_column"]
    # Check if the current table has no document ID column.
    if document_column < 0:
        # Stop the function (the user can use the document list instead).
        return
    # Get the number of the clicked row.
    row_number = results_table.index(clicked_item)
    # Get the original row data (the table could change numbers like 007 into 7).
    row = app_data["current_rows"][row_number]
    # Get the document ID from the row.
    document_id = row[document_column]
    # Check if this row only says that a term was not found.
    if document_id == "Term not found":
        # Stop the function.
        return
    # Open the document in a new window.
    open_document_viewer(document_id)


# ---------------------------------------------------------------
# Ranking functions.
# ---------------------------------------------------------------

# Removes the ranking of the previous search: disables the button and closes the details window.
def clear_ranking():
    app_data["ranking_result"] = None
    ranking_button.config(state="disabled")
    ranking_window = app_data["ranking_window"]
    if ranking_window is not None and ranking_window.winfo_exists():
        ranking_window.destroy()
    app_data["ranking_window"] = None
    app_data["ranking_canvas"] = None


# Updates the scroll area of the ranking window when its content changes size.
def update_scroll_region(event):
    canvas = event.widget.master
    canvas.configure(scrollregion=canvas.bbox("all"))


# Scrolls the ranking window with the mouse wheel (Windows and Linux).
def scroll_ranking_window(event):
    canvas = app_data["ranking_canvas"]
    if canvas is None:
        return
    if event.num == 4:
        canvas.yview_scroll(-3, "units")
    elif event.num == 5:
        canvas.yview_scroll(3, "units")
    else:
        canvas.yview_scroll(-1 * (event.delta // 120), "units")


# Opens the Ranking Details window. It shows the calculation tables of the current query
# one below another. The tables come ready from ranking.py as (title, columns, rows).
def open_ranking_window_clicked():
    ranking_result = app_data["ranking_result"]
    if ranking_result is None:
        return
    # Do not open a second window: bring the open one to the front.
    old_window = app_data["ranking_window"]
    if old_window is not None and old_window.winfo_exists():
        old_window.lift()
        return
    ranking_window = tk.Toplevel(window)
    ranking_window.title("Ranking Details")
    ranking_window.geometry("1050x720")
    ranking_window.minsize(600, 400)
    ranking_window.configure(background=BACKGROUND_COLOR)
    app_data["ranking_window"] = ranking_window
    header_label = tk.Label(ranking_window, text="Ranking for the query: " + ranking_result["query_text"], font=(FONT_NAME, 12, "bold"), bg=HEADER_COLOR, fg=HEADER_TEXT_COLOR, anchor="w", padx=15, pady=10)
    header_label.pack(side="top", fill="x")
    # A canvas with a scrollbar makes the stack of tables scrollable.
    scroll_frame = ttk.Frame(ranking_window)
    scroll_frame.pack(side="top", fill="both", expand=True)
    canvas = tk.Canvas(scroll_frame, bg=BACKGROUND_COLOR, highlightthickness=0)
    scrollbar = ttk.Scrollbar(scroll_frame, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)
    app_data["ranking_canvas"] = canvas
    tables_frame = ttk.Frame(canvas, padding=15)
    canvas.create_window((0, 0), window=tables_frame, anchor="nw")
    tables_frame.bind("<Configure>", update_scroll_region)
    ranking_window.bind("<MouseWheel>", scroll_ranking_window)
    ranking_window.bind("<Button-4>", scroll_ranking_window)
    ranking_window.bind("<Button-5>", scroll_ranking_window)
    # One title and one table for every calculation table, placed one below another.
    for title, column_names, rows in ranking_result["tables"]:
        title_label = ttk.Label(tables_frame, text=title, font=(FONT_NAME, 11, "bold"))
        title_label.pack(anchor="w", pady=(14, 4))
        column_ids = []
        for column_number in range(len(column_names)):
            column_ids.append("column" + str(column_number))
        table = ttk.Treeview(tables_frame, columns=column_ids, show="headings", height=len(rows))
        table.tag_configure("even_row", background=CARD_COLOR)
        table.tag_configure("odd_row", background=STRIPE_COLOR)
        for column_number in range(len(column_names)):
            column_width = max(90, 20 + 8 * len(column_names[column_number]))
            if column_number == 0:
                alignment = "w"
            else:
                alignment = "center"
            table.heading(column_ids[column_number], text=column_names[column_number], anchor=alignment)
            table.column(column_ids[column_number], width=column_width, minwidth=column_width, stretch=False, anchor=alignment)
        row_number = 0
        for row in rows:
            if row_number % 2 == 0:
                row_tag = "even_row"
            else:
                row_tag = "odd_row"
            table.insert("", "end", values=row, tags=(row_tag,))
            row_number = row_number + 1
        table.pack(anchor="w")


# Closes the Collection Tables window if it is open.
def close_collection_window():
    collection_window = app_data["collection_window"]
    if collection_window is not None and collection_window.winfo_exists():
        collection_window.destroy()
    app_data["collection_window"] = None


# Puts a table into a frame with its own vertical and horizontal scrollbars.
# The table scrolls inside the frame, so any number of terms (rows) and documents (columns)
# can be shown without a limit.
def add_scrollable_table(parent, column_names, rows, column_widths=None, row_tags=None):
    table_frame = ttk.Frame(parent)
    table_frame.pack(fill="both", expand=True)
    column_ids = []
    for column_number in range(len(column_names)):
        column_ids.append("column" + str(column_number))
    table = ttk.Treeview(table_frame, columns=column_ids, show="headings")
    vertical_scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=table.yview)
    horizontal_scrollbar = ttk.Scrollbar(table_frame, orient="horizontal", command=table.xview)
    table.configure(yscrollcommand=vertical_scrollbar.set, xscrollcommand=horizontal_scrollbar.set)
    table.tag_configure("even_row", background=CARD_COLOR)
    table.tag_configure("odd_row", background=STRIPE_COLOR)
    for column_number in range(len(column_names)):
        column_width = max(90, 20 + 8 * len(column_names[column_number]))
        if column_number == 0:
            alignment = "w"
            column_width = max(column_width, 150)
        else:
            alignment = "center"
        # Optional: the caller can choose the width of every column.
        if column_widths is not None:
            column_width = column_widths[column_number]
        table.heading(column_ids[column_number], text=column_names[column_number], anchor=alignment)
        # With custom widths the last column also fills the free space on the right.
        fill_space = column_widths is not None and column_number == len(column_names) - 1
        table.column(column_ids[column_number], width=column_width, minwidth=column_width, stretch=fill_space, anchor=alignment)
    row_number = 0
    for row in rows:
        if row_tags is not None:
            row_tag = row_tags[row_number]
        elif row_number % 2 == 0:
            row_tag = "even_row"
        else:
            row_tag = "odd_row"
        table.insert("", "end", values=row, tags=(row_tag,))
        row_number = row_number + 1
    table.grid(row=0, column=0, sticky="nsew")
    vertical_scrollbar.grid(row=0, column=1, sticky="ns")
    horizontal_scrollbar.grid(row=1, column=0, sticky="ew")
    table_frame.rowconfigure(0, weight=1)
    table_frame.columnconfigure(0, weight=1)


# Closes the full index window of the selected model if it is open.
def close_full_index_window():
    full_window = app_data["full_index_window"]
    if full_window is not None and full_window.winfo_exists():
        full_window.destroy()
    app_data["full_index_window"] = None
    app_data["full_index_model"] = ""


# The fixed colour palette of the documents (background colours, the text on them is white).
# Every colour has a contrast of at least 4.5 : 1 with white text, so the labels stay readable.
# The first document gets the first colour, the second document the second colour, and so on.
# When there are more documents than colours, the palette starts again from the first colour.
FULL_INDEX_DOCUMENT_COLORS = [
    "#1D4ED8", "#C2410C", "#15803D", "#7E22CE", "#B91C1C",
    "#0F766E", "#A16207", "#BE185D", "#475569", "#4D7C0F",
]
# The text colour on a document label.
FULL_INDEX_LABEL_TEXT_COLOR = "#FFFFFF"
# The background behind a term heading, and the colour of the small document count next to it.
FULL_INDEX_TERM_BAND_COLOR = "#E5ECF8"
FULL_INDEX_COUNT_COLOR = "#4B5563"
# The colour of a 0 cell in the Term-Document Matrix.
FULL_INDEX_ZERO_COLOR = "#6B7280"


# Returns the data structure of the model with this name. It never mixes the models.
def get_full_index_model(selected_model):
    if selected_model == POSITIONAL_MODEL:
        return app_data["positional_model"]
    if selected_model == INVERTED_MODEL:
        return app_data["inverted_model"]
    if selected_model == MATRIX_MODEL:
        return app_data["matrix_model"]
    raise ValueError("Unknown model: " + str(selected_model))


# Gives every document its own colour. The same document always has the same colour.
# Returns a dictionary: document ID -> background colour.
def build_document_colors(document_ids):
    document_colors = {}
    for document_number in range(len(document_ids)):
        palette_number = document_number % len(FULL_INDEX_DOCUMENT_COLORS)
        document_colors[document_ids[document_number]] = FULL_INDEX_DOCUMENT_COLORS[palette_number]
    return document_colors


# Reads the data of the selected model (and only that model) and puts it in one simple structure.
# "kind" is positional, inverted or matrix. "entries" has one item per term, in alphabetical order:
#   positional: (term, [(document ID, [positions]), ...])   documents in natural order
#   inverted:   (term, [document ID, ...])                  documents in natural order
#   matrix:     (term, [value for every document])          values in the order of document_ids
def build_full_index_data(selected_model):
    model = get_full_index_model(selected_model)
    if model is None:
        raise ValueError("The " + selected_model + " has not been built yet.")
    document_ids = model["document_ids"]
    entries = []
    if selected_model == POSITIONAL_MODEL:
        kind = "positional"
        index = model["index"]
        for term in sorted(index):
            postings = []
            for document_id in document_ids:
                if document_id in index[term]:
                    postings.append((document_id, list(index[term][document_id])))
            entries.append((term, postings))
    elif selected_model == INVERTED_MODEL:
        kind = "inverted"
        index = model["index"]
        for term in sorted(index):
            # The stored list has no fixed order, so the documents are put in natural order here.
            documents_with_term = set(index[term])
            ordered_documents = []
            for document_id in document_ids:
                if document_id in documents_with_term:
                    ordered_documents.append(document_id)
            entries.append((term, ordered_documents))
    else:
        kind = "matrix"
        matrix = model["matrix"]
        for term in sorted(matrix):
            entries.append((term, list(matrix[term])))
    return {"model": selected_model, "kind": kind, "document_ids": document_ids, "entries": entries}


# Creates one colour tag for every document in a Text widget. Returns: document ID -> tag name.
def add_document_tags(text_widget, document_ids, document_colors, label_font):
    document_tags = {}
    for document_number in range(len(document_ids)):
        document_id = document_ids[document_number]
        tag_name = "document" + str(document_number)
        text_widget.tag_configure(tag_name, background=document_colors[document_id], foreground=FULL_INDEX_LABEL_TEXT_COLOR, font=label_font)
        document_tags[document_id] = tag_name
    return document_tags


# Creates the text area that shows an index. The caller fills it and places its scrollbars.
def create_full_index_text(parent, wrap_mode, font):
    text_widget = tk.Text(parent, wrap=wrap_mode, font=font, bg=CARD_COLOR, fg=TEXT_COLOR, relief="flat", padx=14, pady=10, highlightthickness=1, highlightbackground=LINE_COLOR, cursor="arrow")
    return text_widget


# Shows the Positional Index or the Inverted Index as a scrollable text.
# Each term is a heading, and under it every document is one coloured label.
# Positional Index: the label is followed by all positions in square brackets.
# Inverted Index: only the label (this model does not store positions).
# The text wraps at the window edge, so long lists of positions are never clipped.
def build_full_list_view(parent, data, document_colors):
    show_positions = data["kind"] == "positional"
    document_ids = data["document_ids"]
    label_font = tkfont.Font(font=(FONT_NAME, 10, "bold"))
    text_widget = create_full_index_text(parent, "word", (TEXT_FONT_NAME, 10))
    scrollbar = ttk.Scrollbar(parent, orient="vertical", command=text_widget.yview)
    text_widget.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    text_widget.pack(side="left", fill="both", expand=True)
    document_tags = add_document_tags(text_widget, document_ids, document_colors, label_font)
    # With positions, the arrows line up in one column and wrapped lines hang under the arrow.
    entry_margin = 24
    hanging_margin = entry_margin
    if show_positions:
        widest_label = 0
        for document_id in document_ids:
            widest_label = max(widest_label, label_font.measure(" " + document_id + " "))
        hanging_margin = entry_margin + widest_label + 14
    text_widget.tag_configure("term_heading", font=(FONT_NAME, 12, "bold"), foreground=HEADER_COLOR, background=FULL_INDEX_TERM_BAND_COLOR, lmargin1=8, lmargin2=8, spacing1=12, spacing3=3)
    text_widget.tag_configure("term_count", font=(FONT_NAME, 9), foreground=FULL_INDEX_COUNT_COLOR, background=FULL_INDEX_TERM_BAND_COLOR)
    text_widget.tag_configure("entry", lmargin1=entry_margin, lmargin2=hanging_margin, tabs=(str(hanging_margin),), spacing1=2, spacing3=2)
    text_widget.tag_configure("empty_message", font=(FONT_NAME, 11), foreground=GRAY_TEXT_COLOR)
    if len(data["entries"]) == 0:
        text_widget.insert("end", "This index contains no terms.", ("empty_message",))
    for term, postings in data["entries"]:
        if len(postings) == 1:
            count_text = "  (1 document)"
        else:
            count_text = "  (" + str(len(postings)) + " documents)"
        text_widget.insert("end", term, ("term_heading",))
        text_widget.insert("end", count_text, ("term_count",))
        text_widget.insert("end", "\n", ("term_heading",))
        for posting in postings:
            if show_positions:
                document_id = posting[0]
            else:
                document_id = posting
            text_widget.insert("end", " " + document_id + " ", ("entry", document_tags[document_id]))
            if show_positions:
                positions_text = ", ".join(str(position) for position in posting[1])
                text_widget.insert("end", "\t\u2192 [" + positions_text + "]", ("entry",))
            text_widget.insert("end", "\n", ("entry",))
    text_widget.configure(state="disabled")


# Shows the Term-Document Matrix as a text grid: one row per term, one column per document.
# A cell holds the value stored in the matrix. A 1 is shown in the colour of its document.
# The column headings stay visible while the rows scroll vertically. The horizontal scrollbar
# moves the headings and the rows together, and is needed only when there are many documents.
def build_full_matrix_view(parent, data, document_colors):
    document_ids = data["document_ids"]
    matrix_font = (TEXT_FONT_NAME, 10)
    matrix_bold_font = (TEXT_FONT_NAME, 10, "bold")
    # Every column is as wide as its document ID plus one space on each side.
    column_widths = []
    for document_id in document_ids:
        column_widths.append(len(document_id) + 2)
    term_width = len("Term")
    for term, values in data["entries"]:
        term_width = max(term_width, len(term))
    term_width = term_width + 2
    header_text = create_full_index_text(parent, "none", matrix_font)
    header_text.configure(height=1, pady=4)
    body_text = create_full_index_text(parent, "none", matrix_font)
    vertical_scrollbar = ttk.Scrollbar(parent, orient="vertical", command=body_text.yview)
    horizontal_scrollbar = ttk.Scrollbar(parent, orient="horizontal")

    def scroll_both(*arguments):
        header_text.xview(*arguments)
        body_text.xview(*arguments)

    def body_scrolled_horizontally(first, last):
        horizontal_scrollbar.set(first, last)
        header_text.xview_moveto(first)

    horizontal_scrollbar.configure(command=scroll_both)
    body_text.configure(yscrollcommand=vertical_scrollbar.set, xscrollcommand=body_scrolled_horizontally)
    header_text.grid(row=0, column=0, sticky="ew")
    body_text.grid(row=1, column=0, sticky="nsew")
    vertical_scrollbar.grid(row=1, column=1, sticky="ns")
    horizontal_scrollbar.grid(row=2, column=0, sticky="ew")
    parent.rowconfigure(1, weight=1)
    parent.columnconfigure(0, weight=1)
    document_tags_header = add_document_tags(header_text, document_ids, document_colors, matrix_bold_font)
    document_tags_body = add_document_tags(body_text, document_ids, document_colors, matrix_bold_font)
    header_text.tag_configure("term_heading", font=matrix_bold_font, foreground=HEADER_COLOR)
    body_text.tag_configure("term_heading", font=matrix_bold_font, foreground=HEADER_COLOR)
    body_text.tag_configure("odd_row", background=STRIPE_COLOR)
    body_text.tag_configure("zero_cell", foreground=FULL_INDEX_ZERO_COLOR)
    body_text.tag_configure("empty_message", font=(FONT_NAME, 11), foreground=GRAY_TEXT_COLOR)
    # The heading line: "Term" and then one coloured label for every document.
    header_text.insert("end", "Term".ljust(term_width), ("term_heading",))
    for document_number in range(len(document_ids)):
        document_id = document_ids[document_number]
        header_text.insert("end", " ")
        header_text.insert("end", document_id.center(column_widths[document_number]), (document_tags_header[document_id],))
    header_text.configure(state="disabled")
    if len(data["entries"]) == 0:
        body_text.insert("end", "This matrix contains no terms.", ("empty_message",))
    row_number = 0
    for term, values in data["entries"]:
        if row_number % 2 == 1:
            row_tags = ("odd_row",)
        else:
            row_tags = ()
        body_text.insert("end", term.ljust(term_width), ("term_heading",) + row_tags)
        for document_number in range(len(document_ids)):
            document_id = document_ids[document_number]
            value = values[document_number]
            body_text.insert("end", " ", row_tags)
            cell_text = str(value).center(column_widths[document_number])
            if value:
                body_text.insert("end", cell_text, (document_tags_body[document_id],))
            else:
                body_text.insert("end", cell_text, ("zero_cell",) + row_tags)
        body_text.insert("end", "\n", row_tags)
        row_number = row_number + 1
    body_text.configure(state="disabled")


# Opens a window with the full index of the model selected on the first screen.
# Positional Index: every term, its documents and all positions of the term in each document.
# Inverted Index: every term and its documents (no positions, the model does not store them).
# Term-Document Matrix: every term against every document (1 or 0).
# Every document keeps the same colour in all terms. The text scrolls vertically, and horizontally
# only where the content is wider than the window (the matrix with many documents).
def open_full_index_window_clicked():
    if app_data["positional_model"] is None:
        return
    selected_model = model_choice.get()
    # Same model already open: bring it to the front. A different model: replace it.
    old_window = app_data["full_index_window"]
    if old_window is not None and old_window.winfo_exists():
        if app_data["full_index_model"] == selected_model:
            old_window.lift()
            return
        close_full_index_window()
    try:
        data = build_full_index_data(selected_model)
    except Exception as error:
        messagebox.showerror("Full Index", "The full index could not be built.\n\nDetails: " + str(error))
        return
    document_colors = build_document_colors(data["document_ids"])
    full_window = tk.Toplevel(window)
    full_window.title("Full Index - " + selected_model)
    full_window.geometry("1000x650")
    full_window.minsize(600, 380)
    full_window.configure(background=BACKGROUND_COLOR)
    header_label = tk.Label(full_window, text="Full " + selected_model, font=(FONT_NAME, 12, "bold"), bg=HEADER_COLOR, fg=HEADER_TEXT_COLOR, anchor="w", padx=15, pady=10)
    header_label.pack(side="top", fill="x")
    if data["kind"] == "positional":
        explanation = "Each term lists its documents and all 1-based positions of the term in each document."
    elif data["kind"] == "inverted":
        explanation = "Each term lists the documents that contain it. This model does not store positions."
    else:
        explanation = "1 = the term appears in the document, 0 = it does not. Repeated occurrences are not counted."
    summary_text = str(len(data["entries"])) + " terms  |  " + str(len(data["document_ids"])) + " documents  |  " + explanation
    summary_label = tk.Label(full_window, text=summary_text, font=(FONT_NAME, 9), bg=BACKGROUND_COLOR, fg=GRAY_TEXT_COLOR, anchor="w", padx=15, pady=6)
    summary_label.pack(side="top", fill="x")
    view_container = ttk.Frame(full_window, padding=(10, 0, 10, 10))
    view_container.pack(side="top", fill="both", expand=True)
    try:
        if data["kind"] == "matrix":
            build_full_matrix_view(view_container, data, document_colors)
        else:
            build_full_list_view(view_container, data, document_colors)
    except Exception as error:
        full_window.destroy()
        messagebox.showerror("Full Index", "The full index could not be shown.\n\nDetails: " + str(error))
        return
    app_data["full_index_window"] = full_window
    app_data["full_index_model"] = selected_model


# Opens the Collection Tables window. It shows the tables of the whole collection (TF, DF and
# IDF, TF-IDF, document vector lengths, normalized TF-IDF), every term against every document.
# These tables do not depend on the search, so they stay the same while the user searches.
# Each table has its own tab, so the large matrices keep the full window and scroll inside it.
def open_collection_window_clicked():
    if app_data["ranking_data"] is None:
        return
    # Do not open a second window: bring the open one to the front.
    old_window = app_data["collection_window"]
    if old_window is not None and old_window.winfo_exists():
        old_window.lift()
        return
    try:
        tables = build_collection_tables(app_data["ranking_data"], app_data["positional_model"])
    except Exception as error:
        messagebox.showerror("Collection Tables", "The collection tables could not be built.\n\nDetails: " + str(error))
        return
    collection_window = tk.Toplevel(window)
    collection_window.title("Collection Tables")
    collection_window.geometry("1150x700")
    collection_window.minsize(700, 400)
    collection_window.configure(background=BACKGROUND_COLOR)
    app_data["collection_window"] = collection_window
    header_text = "Statistics of the whole collection (" + str(len(app_data["documents"])) + " documents)"
    header_label = tk.Label(collection_window, text=header_text, font=(FONT_NAME, 12, "bold"), bg=HEADER_COLOR, fg=HEADER_TEXT_COLOR, anchor="w", padx=15, pady=10)
    header_label.pack(side="top", fill="x")
    notebook = ttk.Notebook(collection_window)
    notebook.pack(side="top", fill="both", expand=True, padx=10, pady=10)
    for tab_name, title, column_names, rows in tables:
        tab = ttk.Frame(notebook, padding=10)
        notebook.add(tab, text=tab_name)
        title_label = ttk.Label(tab, text=title, font=(FONT_NAME, 11, "bold"))
        title_label.pack(anchor="w", pady=(0, 8))
        add_scrollable_table(tab, column_names, rows)


# ---------------------------------------------------------------
# Screen changing functions.
# ---------------------------------------------------------------

# Shows a short syntax hint under the search box that matches the selected model.
def update_search_hint():
    if model_choice.get() == POSITIONAL_MODEL:
        hint_text = "AND, OR, NOT (uppercase) and ( ). Consecutive words form an exact phrase, e.g. patient care AND NOT medical research."
    else:
        hint_text = "AND, OR, NOT (uppercase) and ( ). Consecutive words mean AND, e.g. patient care AND NOT medical."
    search_hint_label.config(text=hint_text)


# This function runs when the user clicks the Start Searching button.
def open_search_screen_clicked():
    # Check that a dataset was imported before.
    if app_data["positional_model"] is None:
        # Show an error message.
        messagebox.showerror("No Dataset", "Please import a dataset first.")
        # Stop the function.
        return
    # Get the model name that the user selected.
    selected_model = model_choice.get()
    # Show the selected model name on the search screen.
    model_name_label.config(text="Selected model: " + selected_model)
    # Update the help text under the search box.
    update_search_hint()
    # Clear the search box.
    search_entry.delete(0, "end")
    # Clear the results table.
    show_table([], [])
    # Clear the list of documents.
    fill_document_list([])
    # The empty table has no document column.
    app_data["document_column"] = -1
    # Show a hint message.
    set_status(search_status_label, "Type one or more words and click Search.", "info")
    # A new search screen starts without ranking details.
    clear_ranking()
    # Hide the first screen.
    start_frame.pack_forget()
    # Show the search screen.
    search_frame.pack(fill="both", expand=True)
    # Put the cursor inside the search box.
    search_entry.focus_set()


# This function runs when the user clicks the Change Model button.
def change_model_clicked():
    # Close the ranking details of the last search.
    clear_ranking()
    # Hide the search screen.
    search_frame.pack_forget()
    # Show the first screen again.
    start_frame.pack(fill="both", expand=True)


# ---------------------------------------------------------------
# Table and search functions.
# ---------------------------------------------------------------

# This function chooses a readable width for a table column.
def get_column_width(column_name):
    # Check if the column is the Positions column.
    if column_name == "Positions":
        # Positions can be long, so use a wide column.
        return 300
    # Check if the column is the Documents column.
    elif column_name == "Documents":
        # Document lists can be long, so use a very wide column.
        return 400
    # Check if the column is the Term column.
    elif column_name == "Term":
        # Use a medium width for the terms.
        return 150
    # Check if the column is the Document ID column.
    elif column_name == "Document ID":
        # Use a medium width for the document IDs.
        return 140
    # Check if the column is the Matched document column.
    elif column_name == "Matched document":
        # Use a medium width for the matched documents.
        return 160
    # Check if the column is the Starting positions column.
    elif column_name == "Starting positions":
        # Use a wide column because a phrase can start in many places.
        return 220
    # Check if the column is the Phrase token ranges column.
    elif column_name == "Phrase token ranges":
        # Use a wide column because a phrase can match many times.
        return 260
    elif column_name == "Phrase":
        return 220
    # For all other columns (the document columns of the matrix).
    else:
        # Use a small width.
        return 110


# This function chooses the alignment of the text inside a table column.
def get_column_alignment(column_name):
    # Check if this column contains text.
    if column_name in TEXT_COLUMNS:
        # Text is aligned to the left.
        return "w"
    # Otherwise the column contains numbers (the matrix).
    else:
        # Numbers are centered.
        return "center"


# This function shows column names and rows inside the results table.
def show_table(column_names, rows):
    # Go through every old row in the table.
    for old_item in results_table.get_children():
        # Delete the old row.
        results_table.delete(old_item)
    # Create an empty list for safe internal column IDs.
    column_ids = []
    # Go through the numbers of the columns.
    for column_number in range(len(column_names)):
        # Create the ID column0, column1, ... (document names can look like numbers, so we do not use them).
        column_ids.append("column" + str(column_number))
    # Set the new columns of the table.
    results_table["columns"] = column_ids
    # Go through the numbers of the columns again.
    for column_number in range(len(column_names)):
        # Get the internal ID of this column.
        column_id = column_ids[column_number]
        # Get the visible name of this column.
        column_name = column_names[column_number]
        # Get the alignment of this column.
        alignment = get_column_alignment(column_name)
        # Show the column name as the column heading.
        results_table.heading(column_id, text=column_name, anchor=alignment)
        # Choose the width of this column.
        column_width = get_column_width(column_name)
        # Apply the width (stretch=False allows the horizontal scrollbar to work).
        results_table.column(column_id, width=column_width, minwidth=column_width, stretch=False, anchor=alignment)
    # Start counting the rows at 0.
    row_number = 0
    # Go through every result row.
    for row in rows:
        # Check if this is an even row.
        if row_number % 2 == 0:
            # Even rows get the plain color.
            row_tag = "even_row"
        # Otherwise this is an odd row.
        else:
            # Odd rows get the light stripe color.
            row_tag = "odd_row"
        # Add the row at the end of the table.
        results_table.insert("", "end", values=row, tags=(row_tag,))
        # Move to the next row number.
        row_number = row_number + 1
    # Remember the original rows (used when a row is double-clicked).
    app_data["current_rows"] = rows


# Puts the documents of the results table in ranked order (highest similarity first).
#   Positional Index: the rows of one document stay together, the best document comes first.
#   Inverted Index: the documents inside every cell are ordered by rank.
#   Term-Document Matrix: the document columns are ordered by rank.
# Documents that the query did not return come after the ranked ones, in natural order.
# Returns the new column names and the new rows. The content of the table does not change.
def order_results_by_rank(selected_model, column_names, rows, ranked_ids):
    natural_ids = []
    for document in app_data["documents"]:
        natural_ids.append(document[0])
    ordered_ids = list(ranked_ids)
    for document_id in natural_ids:
        if document_id not in ranked_ids:
            ordered_ids.append(document_id)
    if selected_model == POSITIONAL_MODEL:
        new_rows = []
        for document_id in ranked_ids:
            for row in rows:
                if row[0] == document_id:
                    new_rows.append(row)
        return column_names, new_rows
    if selected_model == INVERTED_MODEL:
        new_rows = []
        for row in rows:
            cell_text = row[1]
            # Only a cell with a list of documents is reordered, not "Term not found".
            if cell_text != "Term not found" and cell_text != "No documents":
                padded_text = ", " + cell_text + ", "
                documents_in_cell = []
                for document_id in ordered_ids:
                    if ", " + document_id + ", " in padded_text:
                        documents_in_cell.append(document_id)
                cell_text = ", ".join(documents_in_cell)
            new_rows.append([row[0], cell_text])
        return column_names, new_rows
    # Term-Document Matrix: column 0 is the term, then one column for every document.
    new_column_names = [column_names[0]] + ordered_ids
    new_rows = []
    for row in rows:
        new_row = [row[0]]
        for document_id in ordered_ids:
            new_row.append(row[1 + natural_ids.index(document_id)])
        new_rows.append(new_row)
    return new_column_names, new_rows


# Clears the table, the document list, the ranking and the stored table data, then shows an error message.
# Used for every failed search, so results of an earlier search never stay on the screen.
def clear_results(message):
    show_table([], [])
    fill_document_list([])
    clear_ranking()
    app_data["document_column"] = -1
    set_status(search_status_label, message, "error")


# Runs the typed query on the selected model and shows the result.
# Each model has its own Boolean search function. All of them return the same dictionary:
# columns, rows, matched_ids, missing_terms, error, document_column and single_phrase.
def search_clicked():
    # Check that a dataset was imported before.
    if app_data["positional_model"] is None:
        messagebox.showerror("No Dataset", "Please import a dataset first.")
        return
    query_text = search_entry.get()
    # An empty query is handled like any invalid query: status line only, no popup.
    if query_text.strip() == "":
        clear_results("The search box is empty.")
        return
    selected_model = model_choice.get()
    # Every new search starts without the ranking of the previous one.
    clear_ranking()
    ranking_result = None
    try:
        if selected_model == POSITIONAL_MODEL:
            result = search_positional_boolean(app_data["positional_model"], query_text)
        elif selected_model == INVERTED_MODEL:
            result = search_inverted_boolean(app_data["inverted_model"], query_text)
        else:
            result = search_term_matrix_boolean(app_data["matrix_model"], query_text)
        # Rank the documents the model returned. Ranking only reorders them: it never changes
        # which documents matched. Words under a NOT only exclude documents and are not scored.
        if result["error"] == "" and len(result["matched_ids"]) > 0:
            query_words = get_scoring_words(query_text, selected_model == POSITIONAL_MODEL)
            ranking_result = calculate_ranking(app_data["ranking_data"], app_data["positional_model"], query_words, result["matched_ids"])
            ranking_result["query_text"] = query_text.strip()
    except Exception as error:
        # A real failure (not a bad query): clear the old results first, then show the error.
        clear_results("The search failed: " + str(error))
        messagebox.showerror("Search Error", "The search failed.\n\nDetails: " + str(error))
        return
    # An invalid query is returned as an error message, not raised as an exception.
    if result["error"] != "":
        clear_results("Invalid query: " + result["error"])
        return
    # The table and the document list show the documents in ranked order (highest similarity first).
    column_names = result["columns"]
    rows = result["rows"]
    document_ids = result["matched_ids"]
    if ranking_result is not None:
        column_names, rows = order_results_by_rank(selected_model, column_names, rows, ranking_result["ranked_ids"])
        document_ids = ranking_result["ranked_ids"]
    show_table(column_names, rows)
    app_data["document_column"] = result["document_column"]
    fill_document_list(document_ids)
    # Enable the Ranking Details button when the query returned documents.
    app_data["ranking_result"] = ranking_result
    if ranking_result is not None:
        ranking_button.config(state="normal")
    matched_count = len(result["matched_ids"])
    missing_terms = result["missing_terms"]
    # A query that is one single phrase keeps the messages of the earlier phrase search.
    if result["single_phrase"] != "":
        phrase_text = result["single_phrase"]
        if len(missing_terms) > 0:
            set_status(search_status_label, "No match. These words do not exist in the dataset: " + ", ".join(missing_terms), "error")
        elif matched_count == 0:
            set_status(search_status_label, "No document contains the exact phrase \"" + phrase_text + "\". The words exist, but never next to each other in this order.", "error")
        else:
            set_status(search_status_label, "The exact phrase \"" + phrase_text + "\" was found in " + str(matched_count) + " document(s).", "success")
        return
    missing_text = ""
    if len(missing_terms) > 0:
        missing_text = " Term(s) not found: " + ", ".join(missing_terms)
    if matched_count == 0:
        set_status(search_status_label, "No document matches the query." + missing_text, "error")
    elif missing_text != "":
        set_status(search_status_label, "Query matched " + str(matched_count) + " document(s)." + missing_text, "error")
    else:
        set_status(search_status_label, "Query matched " + str(matched_count) + " document(s).", "success")


# This function runs when the user clicks the Clear button.
def clear_clicked():
    # Clear the search box.
    search_entry.delete(0, "end")
    # Clear the results table.
    show_table([], [])
    # Clear the list of documents.
    fill_document_list([])
    # The empty table has no document column.
    app_data["document_column"] = -1
    # Show a hint message.
    set_status(search_status_label, "Type one or more words and click Search.", "info")
    # Close the ranking details of the cleared search.
    clear_ranking()
    # Put the cursor inside the search box.
    search_entry.focus_set()


# This function runs when the user presses the Enter key in the search box.
def enter_pressed(event):
    # Do the same work as the Search button.
    search_clicked()


# This function runs when the user closes the window.
def close_window():
    # Check if Spark was started.
    if app_data["spark"] is not None:
        # Try to stop Spark.
        try:
            # Stop the Spark session.
            app_data["spark"].stop()
        # If Spark cannot stop, run the line below.
        except Exception:
            # Do nothing and continue closing.
            pass
    # Close the window.
    window.destroy()


# ---------------------------------------------------------------
# Main window.
# ---------------------------------------------------------------

# Create the main window.
window = tk.Tk()
# Set the title of the window.
window.title("Information Retrieval System")
# Set the starting size of the window.
window.geometry("1100x700")
# Set the smallest size the window can have.
window.minsize(1000, 600)
# Set the background color of the window.
window.configure(background=BACKGROUND_COLOR)
# Run close_window when the user closes the window.
window.protocol("WM_DELETE_WINDOW", close_window)
# Create a variable that remembers the selected model.
model_choice = tk.StringVar(value=POSITIONAL_MODEL)


# ---------------------------------------------------------------
# Styles: the colors and fonts of the ttk widgets.
# ---------------------------------------------------------------

# Create the style object.
style = ttk.Style()
# Use the "clam" theme because it allows custom colors on every system.
style.theme_use("clam")
# Set the color of all frames.
style.configure("TFrame", background=BACKGROUND_COLOR)
# Set the colors and the font of all labels.
style.configure("TLabel", background=BACKGROUND_COLOR, foreground=TEXT_COLOR, font=(FONT_NAME, 10))
# Create a style for small gray help labels.
style.configure("Muted.TLabel", background=BACKGROUND_COLOR, foreground=GRAY_TEXT_COLOR, font=(FONT_NAME, 9))
# Set the color of the boxes that have a title.
style.configure("TLabelframe", background=BACKGROUND_COLOR, bordercolor=LINE_COLOR)
# Set the font of the titles of the boxes.
style.configure("TLabelframe.Label", background=BACKGROUND_COLOR, foreground=TEXT_COLOR, font=(FONT_NAME, 11, "bold"))
# Set the look of the radio buttons.
style.configure("TRadiobutton", background=BACKGROUND_COLOR, foreground=TEXT_COLOR, font=(FONT_NAME, 11))
# Set the look of the checkbox.
style.configure("TCheckbutton", background=BACKGROUND_COLOR, foreground=TEXT_COLOR, font=(FONT_NAME, 10))
# Set the look of normal buttons.
style.configure("TButton", font=(FONT_NAME, 10), padding=(12, 6))
# Create a style for the main buttons (blue).
style.configure("Accent.TButton", font=(FONT_NAME, 11, "bold"), padding=(16, 8), background=ACCENT_COLOR, foreground="#FFFFFF")
# Change the color of the main buttons when the mouse is over them or when they are disabled.
style.map("Accent.TButton", background=[("disabled", "#9CA3AF"), ("active", ACCENT_DARK_COLOR)], foreground=[("disabled", "#F3F4F6")])
# Set the look of the table.
style.configure("Treeview", font=(FONT_NAME, 10), rowheight=28, background=CARD_COLOR, fieldbackground=CARD_COLOR, foreground=TEXT_COLOR, bordercolor=LINE_COLOR)
# Set the look of the table headings.
style.configure("Treeview.Heading", font=(FONT_NAME, 10, "bold"), background="#E5EAF3", foreground=TEXT_COLOR, padding=(6, 6))
# Set the colors of the selected table row.
style.map("Treeview", background=[("selected", ACCENT_COLOR)], foreground=[("selected", "#FFFFFF")])
# Set the look of the tabs of the Collection Tables window.
style.configure("TNotebook", background=BACKGROUND_COLOR)
style.configure("TNotebook.Tab", font=(FONT_NAME, 10, "bold"), padding=(14, 6))


# ---------------------------------------------------------------
# First screen.
# ---------------------------------------------------------------

# Create the frame (container) of the first screen.
start_frame = ttk.Frame(window)
# Create the dark bar at the top of the first screen.
start_header = tk.Frame(start_frame, bg=HEADER_COLOR, padx=30, pady=22)
# Place the dark bar at the top.
start_header.pack(side="top", fill="x")
# Create the application title.
title_label = tk.Label(start_header, text="Information Retrieval System", font=(FONT_NAME, 24, "bold"), bg=HEADER_COLOR, fg=HEADER_TEXT_COLOR)
# Place the title on the left.
title_label.pack(anchor="w")
# Create the short description under the title.
subtitle_label = tk.Label(start_header, text="Import a folder of TXT documents, build three index models with Spark, then search them.", font=(FONT_NAME, 11), bg=HEADER_COLOR, fg=HEADER_SUBTEXT_COLOR)
# Place the description under the title.
subtitle_label.pack(anchor="w", pady=(4, 0))
# Create the frame that holds the three steps.
start_body = ttk.Frame(start_frame, padding=25)
# Place the steps below the dark bar.
start_body.pack(side="top", fill="both", expand=True)

# Create the box of step 1.
import_box = ttk.LabelFrame(start_body, text="Step 1: Import a dataset", padding=15)
# Place the box on the screen.
import_box.pack(fill="x", pady=(0, 14))
# Create the Import Dataset button.
import_button = ttk.Button(import_box, text="Import Dataset", style="Accent.TButton", command=import_dataset_clicked)
# Place the button on the first line of the box. The texts below start on new lines.
import_button.pack(anchor="w")
# Create the label that shows the dataset folder.
folder_label = ttk.Label(import_box, text="Dataset folder: (not imported yet)", wraplength=950)
# Place the folder label on the screen.
folder_label.pack(anchor="w", pady=(14, 0))
# Create the label that shows the number of documents.
count_label = ttk.Label(import_box, text="Number of imported documents: 0")
# Place the count label on the screen.
count_label.pack(anchor="w", pady=(4, 0))
# Create the label that shows messages to the user.
start_status_label = ttk.Label(import_box, text="Please import a dataset to begin.", font=(FONT_NAME, 10, "bold"), wraplength=950)
# Place the message label on the screen.
start_status_label.pack(anchor="w", pady=(8, 0))

# Create the box of step 2.
model_box = ttk.LabelFrame(start_body, text="Step 2: Choose a model", padding=15)
# Place the box on the screen.
model_box.pack(fill="x", pady=(0, 14))
# Create the radio button for the Positional Index.
positional_radio = ttk.Radiobutton(model_box, text=POSITIONAL_MODEL, variable=model_choice, value=POSITIONAL_MODEL)
# Place the Positional Index radio button.
positional_radio.pack(anchor="w")
# Create the description of the Positional Index.
positional_description = ttk.Label(model_box, text="Shows the exact positions of every word in every document. Also supports exact phrase search.", style="Muted.TLabel")
# Place the description under its radio button.
positional_description.pack(anchor="w", padx=(26, 0), pady=(0, 10))
# Create the radio button for the Inverted Index.
inverted_radio = ttk.Radiobutton(model_box, text=INVERTED_MODEL, variable=model_choice, value=INVERTED_MODEL)
# Place the Inverted Index radio button.
inverted_radio.pack(anchor="w")
# Create the description of the Inverted Index.
inverted_description = ttk.Label(model_box, text="Shows which documents contain each word.", style="Muted.TLabel")
# Place the description under its radio button.
inverted_description.pack(anchor="w", padx=(26, 0), pady=(0, 10))
# Create the radio button for the Term-Document Matrix.
matrix_radio = ttk.Radiobutton(model_box, text=MATRIX_MODEL, variable=model_choice, value=MATRIX_MODEL)
# Place the Term-Document Matrix radio button.
matrix_radio.pack(anchor="w")
# Create the description of the Term-Document Matrix.
matrix_description = ttk.Label(model_box, text="Shows 1 if a word exists in a document and 0 if it does not. Repeated occurrences do not increase the value.", style="Muted.TLabel")
# Place the description under its radio button.
matrix_description.pack(anchor="w", padx=(26, 0))

# Create the box of step 3.
search_start_box = ttk.LabelFrame(start_body, text="Step 3: Start searching", padding=15)
# Place the box on the screen.
search_start_box.pack(fill="x")
# Create the button that opens the search screen (disabled until a dataset is imported).
open_search_button = ttk.Button(search_start_box, text="Start Searching", style="Accent.TButton", state="disabled", command=open_search_screen_clicked)
# Place the button on the screen.
open_search_button.pack(anchor="w")


# ---------------------------------------------------------------
# Search screen.
# ---------------------------------------------------------------

# Create the frame (container) of the search screen.
search_frame = ttk.Frame(window)
# Create the dark bar at the top of the search screen.
search_header = tk.Frame(search_frame, bg=HEADER_COLOR, padx=25, pady=14)
# Place the dark bar at the top.
search_header.pack(side="top", fill="x")
# Create the label that shows the selected model.
model_name_label = tk.Label(search_header, text="", font=(FONT_NAME, 16, "bold"), bg=HEADER_COLOR, fg=HEADER_TEXT_COLOR)
# Place the model name on the left side.
model_name_label.pack(side="left")
# Create the Change Model button.
change_model_button = ttk.Button(search_header, text="Change Model", command=change_model_clicked)
# Place the button on the right side.
change_model_button.pack(side="right")
# Create the frame that holds everything below the dark bar.
search_body = ttk.Frame(search_frame, padding=(25, 15))
# Place the frame below the dark bar.
search_body.pack(side="top", fill="both", expand=True)

# Create the box that holds the search controls.
search_box = ttk.LabelFrame(search_body, text="Search", padding=12)
# Place the box on the screen.
search_box.pack(fill="x")
# Create a row for the search box and the buttons.
search_row = ttk.Frame(search_box)
# Place the row on the screen.
search_row.pack(fill="x")
# Create the search box.
search_entry = ttk.Entry(search_row, font=(FONT_NAME, 12))
# Place the search box so it uses all free space.
search_entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
# Run the search when the Enter key is pressed inside the search box.
search_entry.bind("<Return>", enter_pressed)
# Create the Search button.
search_button = ttk.Button(search_row, text="Search", style="Accent.TButton", command=search_clicked)
# Place the Search button next to the search box.
search_button.pack(side="left")
# Create the Clear button.
clear_button = ttk.Button(search_row, text="Clear", command=clear_clicked)
# Place the Clear button next to the Search button.
clear_button.pack(side="left", padx=(8, 0))
# Create the Ranking Details button (enabled after a search that returned documents).
ranking_button = ttk.Button(search_row, text="Ranking Details", state="disabled", command=open_ranking_window_clicked)
# Place the Ranking Details button next to the Clear button.
ranking_button.pack(side="left", padx=(8, 0))
# Create the Full Index button (the full index of the selected model, always available).
full_index_button = ttk.Button(search_row, text="Full Index", command=open_full_index_window_clicked)
# Place the Full Index button next to the Ranking Details button.
full_index_button.pack(side="left", padx=(8, 0))
# Create the Collection Tables button (the tables of the whole collection, always available).
collection_button = ttk.Button(search_row, text="Collection Tables", command=open_collection_window_clicked)
# Place the Collection Tables button next to the Ranking Details button.
collection_button.pack(side="left", padx=(8, 0))
# Create the help text under the search box.
search_hint_label = ttk.Label(search_box, text="", style="Muted.TLabel")
# Place the help text on the screen.
search_hint_label.pack(anchor="w", pady=(6, 0))

# Create the label that shows search messages.
search_status_label = ttk.Label(search_body, text="", font=(FONT_NAME, 10, "bold"), wraplength=1000, justify="left")
# Place the message label on the screen.
search_status_label.pack(fill="x", pady=(12, 8))

# Create the frame that holds the results and the document list side by side.
content_frame = ttk.Frame(search_body)
# Place the frame in the free space.
content_frame.pack(fill="both", expand=True)
# Let the results area grow when the window grows.
content_frame.columnconfigure(0, weight=1)
# Let the row grow when the window grows.
content_frame.rowconfigure(0, weight=1)

# Create the box of the results table.
results_box = ttk.LabelFrame(content_frame, text="Results", padding=8)
# Place the results box on the left side.
results_box.grid(row=0, column=0, sticky="nsew")
# Create the frame that holds the table and its scrollbars.
table_frame = ttk.Frame(results_box)
# Place the table frame inside the results box.
table_frame.pack(fill="both", expand=True)
# Create the results table (show="headings" hides the extra empty first column).
results_table = ttk.Treeview(table_frame, show="headings")
# Create the vertical scrollbar.
vertical_scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=results_table.yview)
# Create the horizontal scrollbar.
horizontal_scrollbar = ttk.Scrollbar(table_frame, orient="horizontal", command=results_table.xview)
# Connect the scrollbars to the table.
results_table.configure(yscrollcommand=vertical_scrollbar.set, xscrollcommand=horizontal_scrollbar.set)
# Set the color of the even rows.
results_table.tag_configure("even_row", background=CARD_COLOR)
# Set the color of the odd rows.
results_table.tag_configure("odd_row", background=STRIPE_COLOR)
# Open the document when a row is double-clicked.
results_table.bind("<Double-Button-1>", table_double_clicked)
# Place the table in the top-left cell of the grid.
results_table.grid(row=0, column=0, sticky="nsew")
# Place the vertical scrollbar on the right side of the table.
vertical_scrollbar.grid(row=0, column=1, sticky="ns")
# Place the horizontal scrollbar below the table.
horizontal_scrollbar.grid(row=1, column=0, sticky="ew")
# Let the table row grow when the window grows.
table_frame.rowconfigure(0, weight=1)
# Let the table column grow when the window grows.
table_frame.columnconfigure(0, weight=1)

# Create the box of the document list.
documents_box = ttk.LabelFrame(content_frame, text="Documents", padding=8)
# Place the document box on the right side.
documents_box.grid(row=0, column=1, sticky="ns", padx=(12, 0))
# Create the label that shows how many documents are in the list.
documents_title_label = ttk.Label(documents_box, text="Documents in the results (0)", font=(FONT_NAME, 10, "bold"))
# Place the label at the top of the box.
documents_title_label.pack(anchor="w")
# Create the help text of the document list.
documents_help_label = ttk.Label(documents_box, text="Select a document and click Open, or double-click it.", style="Muted.TLabel", wraplength=190)
# Place the help text under the title.
documents_help_label.pack(anchor="w", pady=(2, 8))
# Create the button that opens the selected document.
open_document_button = ttk.Button(documents_box, text="Open Document", state="disabled", command=open_selected_document_clicked)
# Place the button at the bottom of the box.
open_document_button.pack(side="bottom", fill="x", pady=(8, 0))
# Create the frame that holds the list and its scrollbar.
list_frame = ttk.Frame(documents_box)
# Place the frame in the free space of the box.
list_frame.pack(side="top", fill="both", expand=True)
# Create the list of documents.
document_listbox = tk.Listbox(list_frame, width=22, font=(FONT_NAME, 11), activestyle="none", selectbackground=ACCENT_COLOR, selectforeground="#FFFFFF", relief="flat", highlightthickness=1, highlightbackground=LINE_COLOR, exportselection=False)
# Create the scrollbar of the list.
list_scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=document_listbox.yview)
# Connect the scrollbar to the list.
document_listbox.configure(yscrollcommand=list_scrollbar.set)
# Open the document when an item of the list is double-clicked.
document_listbox.bind("<Double-Button-1>", document_list_double_clicked)
# Place the scrollbar on the right side.
list_scrollbar.pack(side="right", fill="y")
# Place the list on the left side.
document_listbox.pack(side="left", fill="both", expand=True)


# ---------------------------------------------------------------
# Start the program.
# ---------------------------------------------------------------

# Show the first screen.
start_frame.pack(fill="both", expand=True)
# Keep the window open and wait for the user's actions.
window.mainloop()
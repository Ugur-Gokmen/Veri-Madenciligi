import sys
import io
import base64
import contextlib
import traceback
import nbformat
from nbformat.v4 import new_output
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class TeeStream(io.StringIO):
    def __init__(self, orig):
        super().__init__()
        self.orig = orig

    def write(self, s):
        super().write(s)
        self.orig.write(s)
        self.orig.flush()
        return len(s)


def execute_notebook(nb_path):
    nb = nbformat.read(nb_path, as_version=4)
    ns = {}
    captured_figs = []

    def custom_show(*args, **kwargs):
        for fig_num in plt.get_fignums():
            fig = plt.figure(fig_num)
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            b64 = base64.b64encode(buf.read()).decode('ascii')
            captured_figs.append(b64)
        plt.close('all')

    plt.show = custom_show

    exec_count = 1
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != 'code':
            continue
        captured_figs.clear()
        stdout_buf = TeeStream(sys.stdout)
        stderr_buf = io.StringIO()
        cell.outputs = []
        cell.execution_count = exec_count
        exec_count += 1

        print(f'--- [{nb_path}] RUNNING CELL {idx} ---', flush=True)
        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                exec(compile(cell.source, f'<{nb_path}:cell-{idx}>', 'exec'), ns)
        except Exception as e:
            tb = traceback.format_exc()
            cell.outputs.append(new_output(
                output_type='error',
                ename=type(e).__name__,
                evalue=str(e),
                traceback=tb.splitlines()
            ))
            print(f'ERROR in {nb_path} cell {idx}:\n{tb}', flush=True)
            nbformat.write(nb, nb_path)
            raise

        out_text = stdout_buf.getvalue()
        err_text = stderr_buf.getvalue()
        if out_text:
            cell.outputs.append(new_output(output_type='stream', name='stdout', text=out_text))
        if err_text:
            cell.outputs.append(new_output(output_type='stream', name='stderr', text=err_text))
            print(f'=== [{nb_path}] CELL {idx} STDERR ===\n{err_text}', flush=True)
        for b64 in captured_figs:
            cell.outputs.append(new_output(
                output_type='display_data',
                data={'image/png': b64, 'text/plain': ['<Figure>']},
                metadata={}
            ))

    nb.metadata['kernelspec'] = {
        'display_name': 'Python 3',
        'language': 'python',
        'name': 'python3'
    }
    nb.metadata['language_info'] = {
        'name': 'python',
        'version': '3.10'
    }
    nbformat.write(nb, nb_path)
    print(f'Notebook başarıyla çalıştırıldı ve kaydedildi: {nb_path}', flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Kullanım: python araclar/exec_notebook.py <notebook.ipynb>')
    execute_notebook(sys.argv[1])

% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (http://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_get_link_lsp
% MEX interface test for quadriga_lib.get_link_lsp.
% Scope: argument and output handling, 1-based link indices, error paths.
% The values are tested in the Catch2 suite (test_get_link_lsp.cpp).

%% Setup: 2 Tx sites and 2 Rx terminals (4 propagation links), two bands
fn_tx = 'test_get_link_lsp_tx.csv';
fn_rx = 'test_get_link_lsp_rx.csv';
cleanup = onCleanup( @() delete_files( { fn_tx, fn_rx } ) ); %#ok<NASGU>
write_text( fn_tx, 'name,x,y,z,scenario\nA,0,0,25,UMa\nB,1000,0,25,UMa\n' );
write_text( fn_rx, 'name,x,y,z,indoor\nU1,100,0,1.5,0\nU2,900,0,1.5,0\n' );
L = quadriga_lib.layout_csv_read( fn_tx, fn_rx, '', [ 2e9, 3.5e9 ] );
L2 = quadriga_lib.init_link_states( L, '38.901', [], [], 2e9, 0, 100, '', 5 );

%% Basic call: links, bands, DS KF SF ASD ASA ESD ESA XPR
lsp = quadriga_lib.get_link_lsp( L2 );
assertEqual( class( lsp ), 'double' );
assertEqual( size( lsp ), [ 4, 2, 8 ] );
assertTrue( all( isfinite( lsp(:) ) ) && all( lsp(:) > 0 ) );
assertTrue( all( reshape( lsp(:, :, 1), 1, [] ) < 1e-5 ) );                    % DS in s
assertTrue( all( reshape( lsp(:, :, 4:7), 1, [] ) > 0.1 ) );                    % angular spreads in degrees

%% Optional input: 1-based links in the given order; [] = all
ls = quadriga_lib.get_link_lsp( L2, [ 3; 1 ] );
assertElementsAlmostEqual( ls, lsp([ 3, 1 ], :, :), 'relative', 1e-13 );
assertEqual( quadriga_lib.get_link_lsp( L2, [] ), lsp );
ls = quadriga_lib.get_link_lsp( L2, int32( 4 ) );                               % other class
assertElementsAlmostEqual( ls, lsp(4, :, :), 'relative', 1e-13 );

%% Per channel of get_channels_tr38901: 7 sites, one UT per cell; row 4 of chan_ind is the link, 1-based
ant = quadriga_lib.generate_antenna( 'xpol', 10 );
[ chan, ~, layout, ci ] = quadriga_lib.get_channels_tr38901( ant, ant, 'UMa', 3.5e9, 1, 1, [], 1 );
[ ~, ~, site ] = unique( layout.tx.name, 'stable' );                            % site of each Tx node
assertEqual( reshape( double( layout.links.i_tx( ci(4, :) ) ), 1, [] ), reshape( site( ci(1, :) ), 1, [] ) );
assertEqual( reshape( double( layout.links.i_rx( ci(4, :) ) ), 1, [] ), double( ci(2, :) ) );
lsp_all = quadriga_lib.get_link_lsp( layout );
assertEqual( size( lsp_all ), [ numel( layout.links.i_tx ), 1, 8 ] );

%% Outputs: none
quadriga_lib.get_link_lsp( L2, 2 );
assertElementsAlmostEqual( ans, lsp(2, :, :), 'relative', 1e-13 );

%% Errors
assert_throws( @() quadriga_lib.get_link_lsp(), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.get_link_lsp( L2, [], 1 ), 'Wrong number of input arguments.' );
assert_throws( @() out2( L2 ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.get_link_lsp( 1 ), 'Input ''layout'' must be a 1x1 struct.' );
assert_throws( @() quadriga_lib.get_link_lsp( L2, 0 ), 'Entries in ''i_link'' cannot be 0 (1-based index).' );
assert_throws( @() quadriga_lib.get_link_lsp( L2, 5 ), 'Input ''i_link'' has an index outside the links.' );          % C++
assert_throws( @() quadriga_lib.get_link_lsp( L2, [ 1, 1 ] ), 'Input ''i_link'' must not repeat a link.' );             % C++
assert_throws( @() quadriga_lib.get_link_lsp( L ), 'Call ''init_link_states'' first.' );                              % C++
Lm = L2;
Lm.tx.pos(1, 1) = 5;
assert_throws( @() quadriga_lib.get_link_lsp( Lm ), 'The layout has changed since ''init_link_states''' );            % C++

end

% Request 2 outputs so that the output-count guard fires
function out2(varargin)
[~, ~] = quadriga_lib.get_link_lsp( varargin{:} ); %#ok<ASGLU>
end

% Assert that fn() raises an error whose message contains expected (substring).
function assert_throws(fn, expected)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expected)) %#ok<STREMP>
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expected, '", GOT: "', ME.message, '"']);
    end
end
end

% Write a text file; escapes such as \n in the text are converted by fprintf (the texts hold no percent signs)
function write_text(fn, text)
fid = fopen(fn, 'w');
fprintf(fid, text);
fclose(fid);
end

% Delete the files that exist
function delete_files(files)
for n = 1 : numel(files)
    if exist(files{n}, 'file')
        delete(files{n});
    end
end
end
